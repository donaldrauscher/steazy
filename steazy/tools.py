from langchain_core.tools import tool
from steazy.utils import load_all_recipes, find_recipes, format_recipe_to_string

@tool
def get_recipe_by_name(name: str) -> str:
    """
    Look up a cocktail recipe by name.
    
    Args:
        name: The name of the cocktail to search for (e.g. "Negroni", "Old Fashioned").
        
    Returns:
        A formatted string containing the recipe ingredients and instructions, or a list of options if multiple are found.
    """
    recipes = load_all_recipes()
    matches = find_recipes(name, recipes)
    
    if not matches:
        return f"Sorry, I couldn't find a recipe for '{name}'."
    
    # Check for exact match first (case-insensitive)
    exact_match = next((r for r in matches if r.name.lower() == name.lower()), None)
    if exact_match:
         return format_recipe_to_string(exact_match)
         
    if len(matches) == 1:
        return format_recipe_to_string(matches[0])
        
    # Multiple matches found
    options = [f"- {r.name}" for r in matches]
    return f"I found multiple recipes matching '{name}':\n" + "\n".join(options) + "\n\nPlease specify which one you want."

