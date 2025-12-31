import os
import yaml
import glob
from typing import List, Dict, Optional

from langchain_core.prompts import ChatPromptTemplate
from langgraph.func import entrypoint, task

from steazy.models import Recipe, IngredientMatch, FinalFlavorProfile
from steazy.recipes.ingest import save_recipe_to_yaml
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
def match_ingredients_task(ingredients: List[str]) -> Dict[str, str]:
    """
    Uses LLM to match recipe ingredients to canonical keys in the aliases file.
    """
    aliases_data = load_ingredient_aliases()
    canonical_keys = list(aliases_data.keys())
    
    # We can provide a simplified view of aliases to the LLM to save tokens if needed,
    # but for now, let's just provide the keys and maybe some examples if it struggles.
    # Providing the full alias map might be too large if it grows, but let's try providing keys + some context.
    
    # Construct a string representation of the available canonical keys
    keys_str = ", ".join(canonical_keys)
    
    llm = get_llm()
    
    prompt = ChatPromptTemplate.from_template(
        """You are an expert mixologist. Match the following cocktail ingredients to the canonical ingredient keys provided.
        
        Canonical Keys: {keys}
        
        Ingredients to Match: {ingredients}
        
        For each ingredient in the list, find the best matching canonical key. 
        If an ingredient is a specific brand or variation, map it to the closest general category (e.g., "Rittenhouse Rye" -> "rye").
        If there is no suitable match, set the value to null.
        """
    )
    
    # Use with_structured_output if available (Gemini via ChatGoogleGenerativeAI supports it)
    try:
        structured_llm = llm.with_structured_output(IngredientMatch)
        chain = prompt | structured_llm
        
        result = chain.invoke({
            "keys": keys_str,
            "ingredients": ", ".join(ingredients)
        })
        # Filter out None values
        return {k: v for k, v in result.matches.items() if v}
    except Exception as e:
        print(f"Error matching ingredients with structured output: {e}")
        # Fallback to parser if needed, but Gemini usually works well
        return {}

@task
def aggregate_flavors_task(canonical_keys: List[str]) -> List[str]:
    """
    Look up flavor tags for each canonical key and aggregate them.
    """
    flavor_mapping = load_ingredient_flavor_mapping()
    potential_tags = set()
    
    for key in canonical_keys:
        if key in flavor_mapping:
            potential_tags.update(flavor_mapping[key])
            
    return list(potential_tags)

@task
def finalize_profile_task(recipe_name: str, prep: str, potential_tags: List[str]) -> List[str]:
    """
    Uses LLM to select the most appropriate tags for the final profile.
    """
    if not potential_tags:
        return []
        
    llm = get_llm()
    
    prompt = ChatPromptTemplate.from_template(
        """You are an expert mixologist. Determine the final flavor profile for the cocktail "{recipe_name}".
        
        Preparation: {prep}
        
        Based on the ingredients, we have identified the following potential flavor tags:
        {potential_tags}
        
        Select the tags that best describe this specific cocktail.
        - Ensure you include 2-3 core tastes (e.g., sweet, sour, bitter).
        - Include 3-6 flavor character tags (e.g., fruity, herbal, smoky).
        - Include 1-2 structure tags (e.g., refreshing, spirit_forward).
        
        You can also add tags that are missing if they are strongly implied by the combination of ingredients or the cocktail style.
        """
    )
    
    try:
        structured_llm = llm.with_structured_output(FinalFlavorProfile)
        chain = prompt | structured_llm
        
        result = chain.invoke({
            "recipe_name": recipe_name,
            "prep": prep,
            "potential_tags": ", ".join(potential_tags)
        })
        return result.tags
    except Exception as e:
        print(f"Error finalizing profile with structured output: {e}")
        return potential_tags # Fallback to all potential tags

# --- Entrypoint ---

@entrypoint()
def enrich_recipe_workflow(recipe: Recipe) -> List[str]:
    """
    Orchestrates the enrichment process for a single recipe.
    """
    # 1. Extract ingredient names
    ingredient_names = [ing.item for ing in recipe.ingredients]
    
    # 2. Match ingredients to canonical keys
    # match_ingredients_task returns a dict {original_name: canonical_key}
    # We await the result immediately as the next step depends on it
    matches = match_ingredients_task(ingredient_names).result()
    canonical_keys = list(matches.values())
    
    # 3. Aggregate potential flavors
    potential_tags = aggregate_flavors_task(canonical_keys).result()
    
    # 4. Finalize profile with LLM
    final_tags = finalize_profile_task(recipe.name, recipe.prep, potential_tags).result()
    
    return final_tags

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
    # We use return_exceptions=True so one failure doesn't stop the whole batch
    results = enrich_recipe_workflow.batch(
        recipes_to_process, 
        config={"max_concurrency": 10}, 
        return_exceptions=True
    )
    
    count = 0
    
    # 3. Process results
    for recipe, result in zip(recipes_to_process, results):
        if isinstance(result, Exception):
            print(f"Error enriching {recipe.name}: {result}")
            continue
            
        new_tags = result
        
        if new_tags:
            new_tags.sort()
            
            # Check for changes in flavors field
            current_flavors = sorted(recipe.flavors or [])
            if new_tags != current_flavors:
                recipe.flavors = new_tags
                try:
                    save_recipe_to_yaml(recipe, output_dir=RECIPES_DIR)
                    print(f"Updated {recipe.name}")
                    count += 1
                except Exception as e:
                    print(f"Error saving {recipe.name}: {e}")
            else:
                 # Optional: verbose mode
                 # print(f"No changes for {recipe.name}")
                 pass

    print(f"Enrichment complete. Updated {count} recipes.")
