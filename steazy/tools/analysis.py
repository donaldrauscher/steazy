import pandas as pd
from typing import List, Set
from langchain.tools import tool, ToolRuntime

from steazy.utils import load_recipes_dataframe
from steazy.models import BarInventory

@tool
def recommend_ingredients(runtime: ToolRuntime, top_n: int = 5) -> str:
    """
    Analyzes recipes that cannot be made with current inventory and recommends ingredients to buy.
    It identifies ingredients that appear most frequently in the "missing" list for recipes.
    
    Args:
        top_n: Number of top ingredients to return (default 5).
        
    Returns:
        A formatted table of recommended ingredients and their occurrence count in missing recipes.
    """
    bar_inventory: BarInventory = runtime.state["bar_inventory"]
    bar_inventory_set = {i.value for i in bar_inventory.ingredients}

    # Load recipes into DataFrame
    def has_ingredient(row):
        if row['optional']:
            return True
        if not row['canonical_matches']:
            return True
        return bool(set(row['canonical_matches']) & bar_inventory_set)

    df = (
        load_recipes_dataframe()
        .assign(has_ingredient=lambda x: x.apply(has_ingredient, axis=1).astype(int))
    )

    # 1. Determine which recipes are infeasible due to lack of ingredients
    df_infeasible = (
        df
        .groupby('recipe_name', as_index=False)
        .agg({'has_ingredient': 'min'})
        .rename(columns={'has_ingredient': 'has_all_ingredients'})
        .query('has_all_ingredients == 0')
    )

    if len(df_infeasible) == 0:
        return "You can make all recipes in the library! No ingredients to recommend."

    # 2. Filter for missing ingredients in infeasible recipes
    # We only care about rows that are NOT satisfied (these are the blockers)
    df_missing_ingredients = (
        df
        .query('recipe_name in @df_infeasible.recipe_name')
        .query('has_ingredient == 0')
        .explode('canonical_matches')
        .dropna(subset=['canonical_matches'])
        .groupby('canonical_matches', as_index=False)
        .size()
        .sort_values(by='size', ascending=False)
        .rename(columns={'canonical_matches': 'ingredient', 'size': 'n_infeasible_recipes'})
        .head(top_n)
    )

    assert not df_missing_ingredients.empty, "No missing ingredients found in infeasible recipes"

    # Format the output
    result = f"Top {top_n} Recommended Ingredients to Buy:\n\n"
    result += df_missing_ingredients.to_string(header=False)
    
    return result
