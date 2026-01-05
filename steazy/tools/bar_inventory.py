from typing import List, Annotated

from langchain.tools import tool, InjectedToolCallId, ToolRuntime
from langchain.messages import ToolMessage

from langgraph.types import Command

from steazy.utils import resolve_ingredients, load_bar_inventory, save_bar_inventory
from steazy.models import BarInventory, Ingredient

@tool
def add_to_bar(ingredients: List[str], tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
    """
    Add a list of ingredients to the bar inventory.
    The input should be a list of ingredient names as strings (e.g., ["gin", "lime juice"]).
    This tool will resolve them to canonical ingredients and save them.
    Useful when the user wants to update what they have in stock.
    """
    # Resolve strings to canonical ingredients
    resolved_ingredients: List[Ingredient] = resolve_ingredients(ingredients)
    
    # Load existing
    current_ingredients: List[Ingredient] = load_bar_inventory().ingredients

    # Identify new ingredients
    new_ingredients = list(set(resolved_ingredients) - set(current_ingredients))
    
    if not new_ingredients:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content="All ingredients were already in the inventory.",
                        tool_call_id=tool_call_id
                    )
                ]
            }
        )

    # Update and save
    updated_inventory = BarInventory(ingredients=current_ingredients + new_ingredients)
    save_bar_inventory(updated_inventory)
    
    added = [i.value for i in new_ingredients]
    content = f"Added the following ingredients to bar inventory: {', '.join(added)}"

    # Return Command to update state AND provide tool output
    return Command(
        update={
            # Update the 'bar_inventory' key in the agent state
            "bar_inventory": updated_inventory,
            "messages": [
                ToolMessage(
                    content=content,
                    tool_call_id=tool_call_id
                )
            ]
        }
    )

@tool
def get_items_in_bar(runtime: ToolRuntime) -> List[str]:
    """
    Get the list of ingredients currently in the bar inventory.
    """
    state = runtime.state
    bar_inventory: BarInventory = state.get("bar_inventory")
    
    if not bar_inventory or not bar_inventory.ingredients:
        return ["No items in bar inventory."]
        
    return [i.value for i in bar_inventory.ingredients]
