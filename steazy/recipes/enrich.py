import os
import yaml
import glob
from pathlib import Path
from typing import List, Dict, Optional, Any, Iterable, Tuple

from langchain_core.prompts import ChatPromptTemplate
from langgraph.func import entrypoint, task

from steazy.models import Recipe, IngredientMatch, FinalFlavorProfile, Ingredient, Flavor
from steazy.recipes.extract import save_recipe_to_yaml
from steazy.llm import get_llm
from steazy.config import RECIPES_DIR, INGREDIENTS_PATH

# --- Data Loading Helpers ---

def load_ingredients_data() -> Dict:
    """Loads the combined ingredients data."""
    if not os.path.exists(INGREDIENTS_PATH):
        print(f"Warning: Ingredients file not found at {INGREDIENTS_PATH}")
        return {}
    with open(INGREDIENTS_PATH, 'r') as f:
        data = yaml.safe_load(f)
        return data.get('ingredients', {})

def load_ingredient_aliases() -> Dict[str, List[str]]:
    """Returns {canonical_key: [aliases]}"""
    data = load_ingredients_data()
    return {k: v.get('aliases', []) for k, v in data.items()}

def load_ingredient_flavor_mapping() -> Dict[str, List[str]]:
    """Returns {canonical_key: [flavors]}"""
    data = load_ingredients_data()
    return {k: v.get('flavors', []) for k, v in data.items()}

def load_recipe_from_yaml(filepath) -> Recipe:
    with open(filepath, 'r') as f:
        data = yaml.safe_load(f)
    return Recipe(**data)

# --- LangGraph Tasks ---

@task
def match_ingredients_task(ingredients: List[str]) -> Dict[str, List[Ingredient]]:
    """
    Uses LLM to match recipe ingredients to canonical keys in the aliases file.
    Returns: Dict[original_text, List[Ingredient]]
    """
    aliases_data = load_ingredient_aliases()
    
    llm = get_llm()
    
    prompt = ChatPromptTemplate.from_template(
        """You are an expert mixologist. Match the following cocktail ingredients to the canonical ingredient keys provided.

Ingredients to Match:
{% for ing in ingredients %}
- {{ ing }}
{% endfor %}

Canonical Keys and Aliases:
{% for key, aliases in keys_data.items() %}
- {{ key }}{% if aliases %}: {{ aliases | join(', ') }}{% endif %}
{% endfor %}

Instructions:
Return a mapping from the ORIGINAL ingredient string (from the "Ingredients to Match" list above) to EITHER:
- a list of 1+ canonical keys, OR
- null if nothing fits.

Important rules:
- If the ingredient is written as alternatives (e.g. "Lemon twist or olive", "A and/or B"), return a list containing ALL applicable canonical keys.
- If an ingredient is generic but could mean multiple subtypes (e.g. "whiskey"), return a list of keys meaning "any of these" (e.g. "whiskey" -> ["bourbon", "rye", "scotch", "irish_whiskey", "japanese_whisky"]).
- If an ingredient is a specific brand or variation, map it to the closest general category (e.g., "Rittenhouse Rye" -> ["rye"]).
""",
        template_format="jinja2"
    )
    
    try:
        structured_llm = llm.with_structured_output(IngredientMatch)
        chain = prompt | structured_llm
        
        result = chain.invoke({
            "keys_data": aliases_data,
            "ingredients": ingredients
        })
        
        # Normalize + filter out null/empty values.
        normalized: Dict[str, List[Ingredient]] = {}
        for original, maybe_list in result.matches.items():
            if not maybe_list:
                continue
            
            # Deduplicate while preserving order using dict.fromkeys()
            deduped = list(dict.fromkeys(maybe_list))
            
            # Store directly without expansion
            normalized[original] = deduped
            
        return normalized
    except Exception as e:
        print(f"Error matching ingredients with structured output: {e}")
        return {}

def _flatten_ingredient_matches(values: Iterable[Optional[List[Ingredient]]]) -> List[Ingredient]:
    out: List[Ingredient] = []
    for v in values:
        if not v:
            continue
        out.extend(v)
    return out

@task
def aggregate_flavors_task(canonical_keys: List[Ingredient]) -> List[Flavor]:
    """
    Look up flavor tags for each canonical key and aggregate them.
    """
    flavor_mapping = load_ingredient_flavor_mapping()
    potential_tags = set()
    
    for key in canonical_keys:
        # key is Ingredient enum, use .value to get string key for lookup if needed
        # but YAML keys are strings matching the enum values.
        key_str = key.value if hasattr(key, 'value') else str(key)
        
        if key_str in flavor_mapping:
            flavors = flavor_mapping[key_str]
            for f in flavors:
                try:
                    # Ensure we cast string flavors to Flavor enum
                    potential_tags.add(Flavor(f))
                except ValueError:
                    print(f"Warning: Flavor '{f}' from ingredients.yaml for '{key_str}' not found in Flavor Enum.")
            
    return list(potential_tags)

@task
def finalize_profile_task(recipe_name: str, prep: str, potential_tags: List[Flavor]) -> List[Flavor]:
    """
    Uses LLM to select the most appropriate tags for the final profile.
    """
    if not potential_tags:
        return []
        
    llm = get_llm()
    
    # Convert Enum list to string list for prompt
    potential_tags_str = [t.value for t in potential_tags]
    
    prompt = ChatPromptTemplate.from_template(
        """You are an expert mixologist. Determine the final flavor profile for the cocktail "{recipe_name}".
        
        Preparation: {prep}
        
        Based on the ingredients, we have identified the following potential flavor tags:
        {potential_tags}
        
        Select the tags that best describe this specific cocktail.
        - Ensure you include 2-3 core tastes (e.g., sweet, sour, bitter).
        - Include 3-6 flavor character tags (e.g., fruity, herbal, smoky).
        - Include 1-2 structure tags (e.g., refreshing, spirit_forward).
        
        You MUST select tags ONLY from the provided potential tags or from the standard canonical list if strongly implied.
        """
    )
    
    try:
        structured_llm = llm.with_structured_output(FinalFlavorProfile)
        chain = prompt | structured_llm
        
        result = chain.invoke({
            "recipe_name": recipe_name,
            "prep": prep,
            "potential_tags": ", ".join(potential_tags_str)
        })
        return result.tags
    except Exception as e:
        print(f"Error finalizing profile with structured output: {e}")
        return potential_tags # Fallback

# --- Entrypoint ---

@entrypoint()
def enrich_recipe_workflow(recipe: Recipe) -> Recipe:
    """
    Orchestrates the enrichment process for a single recipe.
    Returns the enriched Recipe object.
    """
    # 1. Extract ingredient names (ingredient field)
    # Use ingredient for matching
    ingredient_names = [ing.ingredient for ing in recipe.ingredients]
    
    # 2. Match ingredients to canonical keys
    matches = match_ingredients_task(ingredient_names).result()
    
    # Update recipe ingredients with canonical matches
    for ing in recipe.ingredients:
        if ing.ingredient in matches:
            ing.ingredient_matches = matches[ing.ingredient]
        else:
            # Log warning if no match found
            print(f"Warning: No canonical match found for ingredient '{ing.ingredient}' in recipe '{recipe.name}'")
    
    # Get list of canonical keys present in the recipe
    canonical_keys = _flatten_ingredient_matches(
        ing.ingredient_matches for ing in recipe.ingredients if ing.ingredient_matches
    )
    
    # 3. Aggregate potential flavors
    potential_tags = aggregate_flavors_task(canonical_keys).result()
    
    # 4. Finalize profile with LLM
    final_tags = finalize_profile_task(recipe.name, recipe.prep, potential_tags).result()
    
    recipe.flavors = final_tags
    
    return recipe

# --- Batch Processing Helper ---

def process_library_enrichment(target_name: Optional[str] = None):
    """
    Iterates through the recipes and runs the enrichment workflow in parallel.
    """
    recipe_files = glob.glob(os.path.join(RECIPES_DIR, "*.yaml"))
    
    print(f"Found {len(recipe_files)} recipes.")
    
    recipes_to_process = []
    
    # 1. Load all recipes first
    for recipe_file in recipe_files:
        try:
            recipe = load_recipe_from_yaml(recipe_file)
            
            # If target_name is specified, skip others
            if target_name and recipe.name.lower() != target_name.lower():
                continue
                
            recipes_to_process.append(recipe)
        except Exception as e:
            print(f"Error loading {recipe_file}: {e}")
            
    if not recipes_to_process:
        print("No recipes to process.")
        return

    print(f"Enriching {len(recipes_to_process)} recipes (parallel execution)...")
            
    # 2. Run the workflow in parallel using batch
    results = enrich_recipe_workflow.batch(
        recipes_to_process, 
        config={"max_concurrency": 10}, 
        return_exceptions=True
    )
    
    count = 0
    
    # 3. Process results
    for original_recipe, result in zip(recipes_to_process, results):
        if isinstance(result, Exception):
            print(f"Error enriching {original_recipe.name}: {result}")
            continue
            
        enriched_recipe = result
        
        # We always save if successfully enriched, to ensure schema updates (like ingredient) are persisted
        try:
            save_recipe_to_yaml(enriched_recipe, output_dir=RECIPES_DIR)
            print(f"Updated {enriched_recipe.name}")
            count += 1
        except Exception as e:
            print(f"Error saving {enriched_recipe.name}: {e}")

    print(f"Enrichment complete. Updated {count} recipes.")


def _clear_enrichment_from_recipe_dict(recipe_dict: Dict[str, Any]) -> bool:
    """
    Removes enrichment fields from an on-disk recipe YAML dict in-place.
    Returns True if anything changed.
    """
    changed = False

    # Top-level enrichment
    if 'flavors' in recipe_dict:
        del recipe_dict['flavors']
        changed = True

    # Per-ingredient enrichment
    ingredients = recipe_dict.get('ingredients')
    if isinstance(ingredients, list):
        for ing in ingredients:
            if not isinstance(ing, dict):
                continue
            if 'ingredient_match' in ing:
                del ing['ingredient_match']
                changed = True
            if 'ingredient_matches' in ing:
                del ing['ingredient_matches']
                changed = True

    return changed


def process_library_clear_enrichment(
    target_name: Optional[str] = None,
    *,
    recipes_dir: Optional[Path] = None,
    dry_run: bool = False,
) -> Tuple[int, int]:
    """
    Iterates through the recipes and removes enrichment fields (ingredient matches + flavors).

    - If target_name is provided, only that recipe is modified (case-insensitive exact match).
    - If dry_run is True, prints what would change but does not write files.

    Returns: (files_changed, files_considered)
    """
    recipes_path = Path(recipes_dir) if recipes_dir else Path(RECIPES_DIR)
    recipe_files = glob.glob(str(recipes_path / "*.yaml"))

    considered = 0
    changed_count = 0

    for recipe_file in recipe_files:
        try:
            with open(recipe_file, 'r') as f:
                data = yaml.safe_load(f) or {}
        except Exception as e:
            print(f"Error loading {recipe_file}: {e}")
            continue

        if not isinstance(data, dict):
            continue

        name = data.get('name')
        if target_name and isinstance(name, str):
            if name.lower() != target_name.lower():
                continue
        elif target_name and not isinstance(name, str):
            continue

        considered += 1
        did_change = _clear_enrichment_from_recipe_dict(data)
        if not did_change:
            continue

        changed_count += 1
        if dry_run:
            print(f"Would clear enrichment: {recipe_file}")
            continue

        try:
            with open(recipe_file, 'w') as f:
                yaml.dump(data, f, sort_keys=False, allow_unicode=True)
            print(f"Cleared enrichment: {recipe_file}")
        except Exception as e:
            print(f"Error saving {recipe_file}: {e}")

    return changed_count, considered
