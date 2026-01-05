from typing import List, Optional

from langchain.tools import tool, ToolRuntime

from steazy.utils import (
    format_recipe_to_string, 
    load_all_recipes, 
    find_recipes,
    filter_recipes,
    resolve_ingredients,
    resolve_flavors
)
from steazy.models import BarInventory

@tool
def get_recipe_by_name(name: str, runtime: ToolRuntime) -> str:
    """
    Look up a cocktail recipe by name.
    
    Args:
        name: The name of the cocktail to search for (e.g. "Negroni", "Old Fashioned").
        
    Returns:
        A formatted string containing the recipe ingredients and instructions, or a list of options if multiple are found.
    """

    # note: this is how to get the ingredients in the bar
    # note: you can aldo do something like this to ADD ingredients to the bar
    bar_inventory: BarInventory = runtime.state["bar_inventory"]
    print("Bar inventory:", bar_inventory)

    recipes = load_all_recipes()
    matches = find_recipes(name, recipes)
    
    if not matches:
        return f"Sorry, I couldn't find a recipe for '{name}'."
    
    # Check for exact match first (case-insensitive)
    exact_match = next((r for r in matches if r.name.lower() == name.lower()), None)
    if exact_match:
         return format_recipe_to_string(exact_match, bar_inventory=bar_inventory)
         
    if len(matches) == 1:
        return format_recipe_to_string(matches[0], bar_inventory=bar_inventory)
        
    # Multiple matches found
    options = [f"- {r.name}" for r in matches]
    return f"I found multiple recipes matching '{name}':\n" + "\n".join(options) + "\n\nPlease specify which one you want."

@tool
def search_recipes(
    runtime: ToolRuntime,
    include_ingredients: Optional[List[str]] = None,
    exclude_ingredients: Optional[List[str]] = None,
    flavor_tags: Optional[List[str]] = None,
    max_alcohol_score: Optional[float] = None,
    limit: int = 5,
    limit_to_bar_ingredients: bool = False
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
        limit_to_bar_ingredients: If True, only return recipes that can be made with current bar inventory.
        
    Returns:
        Full details of matching recipes.
    """
    bar_inventory: BarInventory = runtime.state["bar_inventory"]
    recipes = load_all_recipes()

    # Resolve strings to Enums
    resolved_include = resolve_ingredients(include_ingredients) if include_ingredients else None
    resolved_exclude = resolve_ingredients(exclude_ingredients) if exclude_ingredients else None
    resolved_flavors = resolve_flavors(flavor_tags) if flavor_tags else None

    results = filter_recipes(
        recipes, 
        include_ingredients=resolved_include,
        exclude_ingredients=resolved_exclude,
        flavor_tags=resolved_flavors,
        max_alcohol_score=max_alcohol_score,
        limit=limit,
        limit_to_bar_ingredients=limit_to_bar_ingredients,
        bar_inventory=bar_inventory
    )
    
    if not results:
        return "No recipes found matching the criteria."
        
    output = [f"Found {len(results)} recipes matching your criteria:\n"]
    for r in results:
        # Return full details so the agent doesn't need to call get_recipe_by_name
        # Pass inventory so we can see checkmarks/missing ingredients (should be all checkmarks if filtered)
        output.append(format_recipe_to_string(r, bar_inventory=bar_inventory))
        output.append("-" * 40)
        
    return "\n".join(output)
