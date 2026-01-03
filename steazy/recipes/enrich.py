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
from steazy.utils import convert_to_oz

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

def load_ingredient_abv_points() -> Dict[str, float]:
    """Returns {canonical_key: points}"""
    data = load_ingredients_data()
    return {k: float(v.get('abv_points', 0.0)) for k, v in data.items()}

def load_recipe_from_yaml(filepath) -> Recipe:
    with open(filepath, 'r') as f:
        data = yaml.safe_load(f)
    return Recipe(**data)

# --- LangGraph Tasks ---

@task
def match_ingredients_task(recipe: Recipe) -> Dict[str, List[Ingredient]]:
    """
    Uses LLM to match recipe ingredients to canonical keys in the aliases file.
    Returns: Dict[original_text, List[Ingredient]]
    """
    aliases_data = load_ingredient_aliases()
    
    llm = get_llm()
    
    prompt = ChatPromptTemplate.from_template(
        """You are an expert mixologist. Match the following cocktail ingredients to the canonical ingredient keys provided.
        
        Ingredients to Match:
        {% for ing in recipe.ingredients %}
        - {{ ing.ingredient }}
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
            "recipe": recipe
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

@task
def aggregate_flavors_task(recipe: Recipe, flavor_mapping: Dict[str, List[str]]) -> List[Flavor]:
    """
    Look up flavor tags for each canonical key and aggregate them.
    """
    # Flatten ingredient matches from the recipe
    canonical_keys: List[Ingredient] = []
    for ing in recipe.ingredients:
        if ing.ingredient_matches:
            canonical_keys.extend(ing.ingredient_matches)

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
def finalize_profile_task(recipe: Recipe, potential_tags: List[Flavor]) -> List[Flavor]:
    """
    Uses LLM to select the most appropriate tags for the final profile.
    """
    if not potential_tags:
        return []
        
    llm = get_llm()

    prompt = ChatPromptTemplate.from_template(
        """You are an expert mixologist. Determine the final flavor profile for the cocktail "{{ recipe.name}}".
        
        Ingredients:
        {%- for ing in recipe.ingredients %}
        - {{ ing.ingredient }}
        {%- endfor %}

        {% if recipe.prep -%}
        Preparation: {{ recipe.prep }}
        {%- endif %}
        
        Based on the ingredients, we have identified the following potential flavor tags:
        {%- for tag in potential_tags %}
        - {{ tag.value }}
        {%- endfor %}
        
        Select the flavor tags from this list that best describe this specific cocktail.

        You MUST select tags ONLY from the provided potential tags or from the standard canonical list if strongly implied.
        """,
        template_format="jinja2"
    )
    
    try:
        structured_llm = llm.with_structured_output(FinalFlavorProfile)
        chain = prompt | structured_llm
        
        result = chain.invoke({
            "recipe": recipe,
            "potential_tags": potential_tags
        })
        return result.tags
    except Exception as e:
        print(f"Error finalizing profile with structured output: {e}")
        return potential_tags # Fallback

@task
def calculate_alcohol_score_task(recipe: Recipe, abv_points_map: Dict[str, float]) -> Optional[float]:
    """
    Calculates the alcohol score in 'Standard Drinks'.
    1 Standard Drink = 1.5 oz of 40% Spirit (1.0 points).
    """
    total_effective_oz = 0.0
    
    for ing in recipe.ingredients:
        # 1. Determine volume in oz
        if not ing.quantity or not ing.unit:
            continue
            
        try:
            qty_float = float(ing.quantity)
        except (ValueError, TypeError):
            continue
            
        vol_oz = convert_to_oz(qty_float, ing.unit)
        if vol_oz is None:
            continue
            
        # 2. Determine points (ABV Multiplier)
        points = 0.0
        if ing.ingredient_matches:
            # Use points from the first match
            first_match = ing.ingredient_matches[0]
            key_str = first_match.value if hasattr(first_match, 'value') else str(first_match)
            points = float(abv_points_map.get(key_str, 0.0))
            
        total_effective_oz += vol_oz * points
        
    # Normalize to Standard Drinks (1.5 oz spirit = 1 Drink)
    standard_drinks = total_effective_oz / 1.5
    
    return round(standard_drinks, 2)

@task
def auto_tag_recipe_task(recipe: Recipe) -> List[str]:
    """
    Applies auto-tags based on recipe metadata (name, ingredients, etc.).
    Currently tags 'steazy' if keywords are found in the name.
    """
    tags = recipe.tags if recipe.tags else []
    
    if recipe.name:
        name_lower = recipe.name.lower()
        if any(keyword in name_lower for keyword in ["steve's", "steves", "steazy"]):
            if "steazy" not in tags:
                tags.append("steazy")
                
    return tags

# --- Entrypoint ---

@entrypoint()
def enrich_recipe_workflow(recipe: Recipe) -> Recipe:
    """
    Orchestrates the enrichment process for a single recipe.
    Returns the enriched Recipe object.
    """
    # 0. Load static data
    flavor_mapping = load_ingredient_flavor_mapping()
    abv_points_map = load_ingredient_abv_points()

    # 1. Match ingredients to canonical keys
    matches = match_ingredients_task(recipe).result()
    
    # Update recipe ingredients with canonical matches
    for ing in recipe.ingredients:
        if ing.ingredient in matches:
            ing.ingredient_matches = matches[ing.ingredient]
        else:
            # Log warning if no match found
            print(f"Warning: No canonical match found for ingredient '{ing.ingredient}' in recipe '{recipe.name}'")
    
    # 2. Calculate alcohol score
    score = calculate_alcohol_score_task(recipe, abv_points_map).result()
    recipe.alcohol_score = score

    # 3. Aggregate potential flavors
    potential_tags = aggregate_flavors_task(recipe, flavor_mapping).result()
    
    # 4. Finalize profile with LLM
    final_tags = finalize_profile_task(recipe, potential_tags).result()
    
    recipe.flavors = final_tags

    # 5. Auto-tag recipe
    recipe.tags = auto_tag_recipe_task(recipe).result()
    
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


def _clear_enrichment_from_recipe_dict(data: Dict[str, Any]) -> bool:
    """Removes enrichment fields from recipe dict in-place. Returns True if changed."""
    changed = data.pop('flavors', None) is not None
    changed |= (data.pop('alcohol_score', None) is not None)
    
    for ing in [i for i in data.get('ingredients', []) if isinstance(i, dict)]:
        changed |= (ing.pop('ingredient_match', None) is not None)
        changed |= (ing.pop('ingredient_matches', None) is not None)
        
    return changed


def process_library_clear_enrichment(
    target_name: Optional[str] = None, *, recipes_dir: Optional[Path] = None, dry_run: bool = False
) -> Tuple[int, int]:
    """Iterates recipes to remove enrichment fields (ingredient matches + flavors)."""
    path = Path(recipes_dir or RECIPES_DIR)
    target_name = target_name.lower() if target_name else None
    changed_count, considered = 0, 0

    for file in path.glob("*.yaml"):
        try:
            with open(file) as f:
                data = yaml.safe_load(f) or {}
            
            if not isinstance(data, dict): continue
            
            name = str(data.get('name', '')).lower()
            if target_name and name != target_name:
                continue

            considered += 1
            if _clear_enrichment_from_recipe_dict(data):
                changed_count += 1
                if dry_run:
                    print(f"Would clear enrichment: {file}")
                else:
                    with open(file, 'w') as f:
                        yaml.dump(data, f, sort_keys=False, allow_unicode=True)
                    print(f"Cleared enrichment: {file}")
        
        except Exception as e:
            print(f"Error processing {file}: {e}")

    return changed_count, considered
