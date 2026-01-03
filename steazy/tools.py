from typing import List, Optional
from langchain_core.tools import tool
from steazy.utils import load_all_recipes, find_recipes, format_recipe_to_string, filter_recipes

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

@tool
def search_recipes(
    include_ingredients: Optional[List[str]] = None,
    exclude_ingredients: Optional[List[str]] = None,
    flavor_tags: Optional[List[str]] = None,
    max_alcohol_score: Optional[float] = None,
    limit: int = 5
) -> str:
    """
    Search for recipes based on structured filters.
    Returns full recipe details (ingredients and prep) for the matches.
    
    Args:
        include_ingredients: List of ingredients that MUST be present (e.g. ["gin", "lime"]).
        exclude_ingredients: List of ingredients that MUST NOT be present.
        flavor_tags: List of flavor profile tags (e.g. ["bitter", "citrus"]). Recipes must match ALL tags.
        max_alcohol_score: Maximum estimated alcohol score.
        limit: Maximum number of results to return (default 5).
        
    Returns:
        Full details of matching recipes.
    """
    recipes = load_all_recipes()
    results = filter_recipes(
        recipes, 
        include_ingredients=include_ingredients,
        exclude_ingredients=exclude_ingredients,
        flavor_tags=flavor_tags,
        max_alcohol_score=max_alcohol_score,
        limit=limit
    )
    
    if not results:
        return "No recipes found matching the criteria."
        
    output = [f"Found {len(results)} recipes matching your criteria:\n"]
    for r in results:
        # Return full details so the agent doesn't need to call get_recipe_by_name
        output.append(format_recipe_to_string(r))
        output.append("-" * 40)
        
    return "\n".join(output)
