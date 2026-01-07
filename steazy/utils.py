import re
import yaml
import glob
from typing import List, Optional, Set

import pandas as pd
from jinja2 import Template
from fuzzywuzzy import process

from steazy.config import RECIPES_DIR, INVENTORY_PATH
from steazy.models import Recipe, Ingredient, Flavor, BarInventory

def normalize_recipe_fractions(recipe_dict):
    """Recursively clean up fraction characters in the recipe dict."""
    replacements = {
        '\xbc': '1/4',
        '\xbd': '1/2',
        '\xbe': '3/4',
        '\u2153': '1/3',
        '\u2154': '2/3',
        '\u215b': '1/8',
        '\u215c': '3/8',
        '\u215d': '5/8',
        '\u215e': '7/8',
    }
    
    def clean_text(text):
        if not isinstance(text, str):
            return text
        for char, replacement in replacements.items():
            if char in text:
                # Add space if preceded by a digit
                pattern = r'(\d)' + char
                text = re.sub(pattern, r'\1 ' + replacement, text)
                text = text.replace(char, replacement)
        
        # Heuristic fix for missing spaces between number and unit (e.g. "1oz" -> "1 oz")
        units = ['oz', 'ounce', 'ml', 'cl', 'dash', 'tsp', 'tbsp', 'drop', 'lb', 'kg', 'g', 'liter', 'quart', 'pint', 'cup']
        for unit in units:
            pattern = r'(\d)(' + unit + r')\b'
            text = re.sub(pattern, r'\1 \2', text, flags=re.IGNORECASE)
            pattern_frac = r'(\d/\d)(' + unit + r')\b'
            text = re.sub(pattern_frac, r'\1 \2', text, flags=re.IGNORECASE)
            
        # Standardize units: "oz.", "ounce", "ounces" -> "oz"
        text = re.sub(r'\bounces?\b', 'oz', text, flags=re.IGNORECASE)
        text = re.sub(r'\boz\.', 'oz', text, flags=re.IGNORECASE)
            
        return text

    if isinstance(recipe_dict, dict):
        return {k: normalize_recipe_fractions(v) for k, v in recipe_dict.items()}
    elif isinstance(recipe_dict, list):
        return [normalize_recipe_fractions(i) for i in recipe_dict]
    else:
        return clean_text(recipe_dict)

def to_float(value):
    """
    Converts a quantity string (e.g. "1 1/2", "1/4") to a float.
    Returns the float if successful, otherwise returns the original value.
    """
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return value
    
    value = value.strip()
    if not value:
        return None
        
    try:
        # Handle "1 1/2" -> 1.5
        parts = value.split()
        total = 0.0
        for part in parts:
            if '/' in part:
                num, denom = part.split('/')
                total += float(num) / float(denom)
            else:
                total += float(part)
        return total
    except ValueError:
        return value # Return original string if not parseable

def convert_to_oz(quantity: float, unit: str) -> Optional[float]:
    """
    Converts a given quantity and unit to ounces (oz).
    Returns None if the unit is unknown.
    """
    if unit is None:
        return None
        
    unit = unit.lower().strip().rstrip('s.') # Normalize: remove 's', '.', etc.
    
    if unit in ['oz', 'ounce', 'fluid ounce']:
        return quantity
    elif unit in ['ml', 'milliliter']:
        return quantity * 0.033814
    elif unit in ['cl', 'centiliter']:
        return quantity * 0.33814
    elif unit in ['l', 'liter', 'litre']:
        return quantity * 33.814
    elif unit in ['tsp', 'teaspoon']:
        return quantity * 0.16667 # 1/6 oz
    elif unit in ['tbsp', 'tablespoon']:
        return quantity * 0.5
    elif unit in ['barspoon', 'bsp']:
        return quantity * 0.125 # Approx 1/8 oz
    elif unit in ['dash']:
        return quantity * 0.03125 # 1/32 oz
    elif unit in ['drop']:
        return quantity * 0.00169 # very rough approx
    elif unit in ['cup']:
        return quantity * 8.0
    elif unit in ['pint', 'pt']:
        return quantity * 16.0
    elif unit in ['quart', 'qt']:
        return quantity * 32.0
    elif unit in ['gal', 'gallon']:
        return quantity * 128.0
    
    return None

def load_all_recipes() -> List[Recipe]:
    """Loads all recipes from YAML files in the recipes directory."""
    recipes = []
    for filepath in glob.glob(str(RECIPES_DIR / "*.yaml")):
        try:
            with open(filepath, 'r') as f:
                data = yaml.safe_load(f)
                recipes.append(Recipe(**data))
        except Exception as e:
            print(f"Error loading recipe {filepath}: {e}")
    return recipes

def load_recipes_dataframe() -> pd.DataFrame:
    """Loads all recipes into a normalized pandas DataFrame."""
    recipes = load_all_recipes()
    data = []
    for r in recipes:
        for ing in r.ingredients:
            data.append({
                "recipe_name": r.name,
                "ingredient": ing.ingredient,
                "quantity": ing.quantity,
                "unit": ing.unit,
                "optional": ing.optional,
                "canonical_matches": [m.value for m in ing.ingredient_matches] if ing.ingredient_matches else []
            })
    
    if not data:
        return pd.DataFrame(columns=["recipe_name", "ingredient", "quantity", "unit", "optional", "canonical_matches"])
        
    return pd.DataFrame(data)

def find_recipes(query: str, recipes: List[Recipe], limit: int = 5) -> List[Recipe]:
    """
    Finds the best matching recipes for the given query using fuzzy matching.
    Returns a list of matching recipes with score > 65.
    """
    if not recipes:
        return []
        
    recipe_names = [r.name for r in recipes]
    
    # Get top N matches
    results = process.extract(query, recipe_names, limit=limit)
    
    matched_recipes = []
    seen_names = set()
    
    for name, score in results:
        # Use a slightly higher threshold for multiple matches to be relevant
        if score > 65:
            # Find the recipe object
            for r in recipes:
                if r.name == name and r.name not in seen_names:
                    matched_recipes.append(r)
                    seen_names.add(r.name)
                    break
                    
    return matched_recipes

def resolve_ingredients(terms: List[str], threshold: int = 80) -> List[Ingredient]:
    """
    Resolves a list of string terms to Ingredient enums using fuzzy matching.
    Returns the best match for each term.
    """
    if not terms:
        return []
    
    resolved = []
    all_choices = [i.value for i in Ingredient]
    
    for term in terms:
        result = process.extractOne(term, all_choices)
        if result and result[1] >= threshold:
            resolved.append(Ingredient(result[0]))
            
    return resolved

def resolve_flavors(terms: List[str], threshold: int = 80) -> List[Flavor]:
    """
    Resolves a list of string terms to Flavor enums using fuzzy matching.
    Returns the best match for each term.
    """
    if not terms:
        return []
        
    resolved = []
    all_choices = [f.value for f in Flavor]
    
    for term in terms:
        result = process.extractOne(term, all_choices)
        if result and result[1] >= threshold:
            resolved.append(Flavor(result[0]))
            
    return resolved

def filter_recipes(
    recipes: List[Recipe],
    include_ingredients: Optional[List[Ingredient]] = None,
    exclude_ingredients: Optional[List[Ingredient]] = None,
    flavor_tags: Optional[List[Flavor]] = None,
    max_alcohol_score: Optional[float] = None,
    limit: int = 10,
    limit_to_bar_ingredients: bool = False,
    bar_inventory: Optional[BarInventory] = None
) -> List[Recipe]:
    """
    Filters recipes using strict Ingredient and Flavor enums.
    """
    filtered = recipes
    
    # Filter by available ingredients in bar
    if limit_to_bar_ingredients and bar_inventory:
        inventory_set = {i for i in bar_inventory.ingredients}
        
        def can_make_recipe(r: Recipe) -> bool:
            for ing in r.ingredients:
                if ing.optional:
                    continue
                    
                # If no matches defined, assume we have it (e.g. specialized garnish, ice, etc)
                if not ing.ingredient_matches:
                    continue
                    
                # Check if ANY of the allowed matches are in our inventory
                # e.g. Recipe asks for "Whiskey" (matches: Bourbon, Rye). 
                # If we have Bourbon, we are good.
                matches = set(ing.ingredient_matches)
                if not matches.intersection(inventory_set):
                    return False
            return True

        filtered = [r for r in filtered if can_make_recipe(r)]
    
    # Filter by included ingredients
    if include_ingredients:
        for target_ing in include_ingredients:
            filtered = [
                r for r in filtered 
                if any(
                    target_ing == ing.ingredient or 
                    (ing.ingredient_matches and target_ing in ing.ingredient_matches)
                    for ing in r.ingredients
                )
            ]

    # Filter by excluded ingredients
    if exclude_ingredients:
        for target_ing in exclude_ingredients:
            filtered = [
                r for r in filtered 
                if not any(
                    target_ing == ing.ingredient or 
                    (ing.ingredient_matches and target_ing in ing.ingredient_matches)
                    for ing in r.ingredients
                )
            ]
        
    # Filter by flavor tags
    if flavor_tags:
        # Recipe must match ALL requested flavor tags
        target_flavors = set(flavor_tags)
        filtered = [
            r for r in filtered 
            if r.flavors and target_flavors.issubset({f for f in r.flavors})
        ]
        
    # Filter by alcohol score
    if max_alcohol_score is not None:
        filtered = [r for r in filtered if r.alcohol_score is not None and r.alcohol_score <= max_alcohol_score]
        
    return filtered[:limit]

RECIPE_TEMPLATE = """
{% if is_steazy_variation %}*** STEAZY VARIATION ***
{% endif %}
**{{ recipe.name }}**
{% if flavor_strs %}*Flavor Profile: {{ flavor_strs|join(', ') }}*
{% endif %}
{% if missing_count is not none %}
{% if missing_count == 0 %}✅ You have all ingredients!
{% else %}❌ Missing {{ missing_count }} ingredient(s)
{% endif %}
{% endif %}
**Ingredients:**
{% for item in ingredients_display %}
- {{ item.quantity }}{{ item.unit }} {{ item.name }} {% if item.missing %}(MISSING){% endif %}
{% endfor %}

**Preparation:**
{{ recipe.prep }}
""".strip()

def format_recipe_to_string(recipe: Recipe, bar_inventory: Optional[BarInventory] = None) -> str:
    """Formats a recipe into a readable string for the user."""
    
    # 1. Determine availability of ingredients if inventory is provided
    missing_count = 0
    ingredients_display = []
    
    inventory_set = set()
    if bar_inventory:
        inventory_set = {i for i in bar_inventory.ingredients}

    for ing in recipe.ingredients:
        is_missing = False
        if bar_inventory:
            # Check if canonical matches overlap with inventory
            matches = set(ing.ingredient_matches) if ing.ingredient_matches else set()
            # If no matches defined, we can't verify, assume missing? 
            # Or if it's a garnish/twist/etc maybe we don't track it. 
            # For now, if we have matches, check them.
            if matches:
                if not matches.intersection(inventory_set):
                    is_missing = True
                    if not ing.optional:
                        missing_count += 1
        
        quantity = ing.quantity if ing.quantity else ""
        unit = f" {ing.unit}" if ing.unit else ""
        
        ingredients_display.append({
            "quantity": quantity,
            "unit": unit,
            "name": ing.ingredient,
            "missing": is_missing
        })

    # 2. Prepare other template variables
    is_steazy_variation = False
    if recipe.tags and "steazy" in [t.lower() for t in recipe.tags]:
        is_steazy_variation = True

    flavor_strs = []
    if recipe.flavors:
        flavor_strs = [f.value if hasattr(f, 'value') else str(f) for f in recipe.flavors]

    # 3. Render
    template = Template(RECIPE_TEMPLATE)
    return template.render(
        recipe=recipe,
        is_steazy_variation=is_steazy_variation,
        flavor_strs=flavor_strs,
        ingredients_display=ingredients_display,
        missing_count=missing_count if bar_inventory else None
    )

def load_bar_inventory() -> BarInventory:
    """Loads the bar inventory from disk."""
    ingredients = []
    if INVENTORY_PATH.exists():
        with open(INVENTORY_PATH, "r") as f:
            data = yaml.safe_load(f)
            if data and "ingredients" in data:
                # Convert string values back to Ingredient enum
                for ing_str in data["ingredients"]:
                    try:
                        ingredients.append(Ingredient(ing_str))
                    except ValueError:
                        continue # Skip invalid ingredients
    return BarInventory(ingredients=ingredients)

def save_bar_inventory(inventory: BarInventory) -> None:
    """Saves the bar inventory to disk."""
    with open(INVENTORY_PATH, "w") as f:
        # Convert Ingredient enum to list of strings
        data = {
            "ingredients": [i.value for i in inventory.ingredients]
        }
        yaml.dump(data, f)
