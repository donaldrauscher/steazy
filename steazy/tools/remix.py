from typing import List, Optional, Literal, Dict, Any
from langchain.tools import tool, ToolRuntime
from jinja2 import Template

from steazy.llm import get_llm
from steazy.utils import load_all_recipes, find_recipes, format_recipe_to_string
from steazy.models import BarInventory, RemixTargetProfile, RemixConstraints, RemixedRecipe
from steazy.recipes.enrich import enrich_recipe_workflow

# --- Prompt Template ---

REMIX_PROMPT = Template("""
You are an expert mixologist and cocktail historian.
Your task is to REMIX an existing cocktail recipe based on specific constraints and style goals.

### The Original Recipe
Name: {{ recipe.name }}
Ingredients:
{% for ing in recipe.ingredients %}
- {{ ing.quantity or '' }} {{ ing.unit or '' }} {{ ing.ingredient }}
{% endfor %}
Prep: {{ recipe.prep }}

### Remix Request
**Type:** {{ remix_type }}
{% if constraints %}
**Constraints:**
{% if constraints.avoid_ingredients %}- Avoid: {{ constraints.avoid_ingredients|join(', ') }}{% endif %}
{% if constraints.require_ingredients %}- Require: {{ constraints.require_ingredients|join(', ') }}{% endif %}
{% if constraints.max_alcohol_score %}- Max Alcohol Score: {{ constraints.max_alcohol_score }}{% endif %}
{% endif %}
{% if target_profile %}
**Target Profile:**
{% if target_profile.flavor_tags %}- Flavors: {{ target_profile.flavor_tags|join(', ') }}{% endif %}
{% if target_profile.structure_tags %}- Structure: {{ target_profile.structure_tags|join(', ') }}{% endif %}
{% endif %}

### Remixing Rules
1. **Preserve Balance:** Use your knowledge of cocktail ratios (sour, stirred, etc.) to keep the drink palatable.
2. **Respect the "Remix Type":**
   - *Substitution:* Swap ingredients with similar function (e.g. sweet for sweet, base for base) but different flavor.
   - *Low Alcohol:* Reduce ABV using low-proof modifiers, sherries, or non-alcoholic substitutes while maintaining volume and mouthfeel.
   - *Inventory Fit:* Use ONLY ingredients common in a standard bar or specified in the inventory.
   - *Style:* Transform the drink's category (e.g. make a Martini into a Sour, or a Negroni into a Spritz).
   - *Flavor:* Adjust the profile (e.g. make it spicy, smoky, or fruity).
   - *Structural:* Change the base spirit or ratio template while keeping the core flavor idea.
3. **Be Authentic:** Don't just make things up that won't work. Explain your logic like a bartender.

### Inventory Context
{% if bar_inventory %}
The user has the following ingredients available (prioritize these if possible):
{% for ingredient in bar_inventory.ingredients %}
- {{ ingredient.value }}
{% endfor %}
{% endif %}

Output the new recipe strictly in the requested JSON format.
""")

# --- Tool Definition ---

@tool
def remix_recipe(
    base_recipe: str,
    remix_type: Literal["substitution", "low_alcohol", "inventory_fit", "style", "flavor", "structural"],
    runtime: ToolRuntime,
    constraints: Optional[RemixConstraints] = None,
    target_profile: Optional[RemixTargetProfile] = None,
) -> str:
    """
    Remixes a cocktail recipe based on specific goals (substitution, low-abv, style change, etc).
    
    Args:
        base_recipe: Name of the recipe to start from.
        remix_type: One of "substitution", "low_alcohol", "inventory_fit", "style", "flavor", "structural".
        constraints: Constraints for the remix (avoid/require ingredients, max alcohol).
        target_profile: Target flavor and structure profile.
    """
    # 1. Find Base Recipe
    recipes = load_all_recipes()
    matches = find_recipes(base_recipe, recipes, limit=1)
    if not matches:
        return f"Could not find a base recipe matching '{base_recipe}'."
    
    original_recipe = matches[0]
    
    # 2. Prepare Context
    bar_inventory: BarInventory = runtime.state.get("bar_inventory")
    
    # 3. Build Prompt
    prompt = REMIX_PROMPT.render(
        recipe=original_recipe,
        remix_type=remix_type,
        constraints=constraints,
        target_profile=target_profile,
        bar_inventory=bar_inventory
    )
    
    # 4. Call LLM to generate RemixedRecipe
    llm = get_llm()
    structured_llm = llm.with_structured_output(RemixedRecipe)
    
    try:
        remixed_recipe: RemixedRecipe = structured_llm.invoke(prompt)
    except Exception as e:
        return f"Error generating remix: {str(e)}"
    
    # 5. Enrich the Recipe
    # The enrichment workflow calculates alcohol_score, flavors, and canonical ingredient matches
    # We invoke it with the RemixedRecipe (which is a subclass of Recipe, so it should work)
    try:
        remixed_recipe = enrich_recipe_workflow.invoke(remixed_recipe)
        assert hasattr(remixed_recipe, 'explanation'), "Enrichment workflow returned a recipe without an explanation field. Ensure RemixedRecipe is preserved."
    except Exception as e:
        print(f"Enrichment failed: {e}")
        pass

    # 6. Format Output
    # Reuse standard formatting, but add the remix explanation header
    # We pass the (now enriched) remixed_recipe
    recipe_str = format_recipe_to_string(remixed_recipe, bar_inventory=bar_inventory)
    
    output = f"🔄 **REMIX: {remixed_recipe.name}**\n"
    output += f"*(Remixed from {original_recipe.name})*\n\n"
    output += f"**Bartender's Notes:** {remixed_recipe.explanation}\n\n"
    output += recipe_str
    
    return output
