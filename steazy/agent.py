import click
import yaml
from typing import Any
from jinja2 import Template

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import before_agent
from langgraph.checkpoint.memory import MemorySaver
from langgraph.runtime import Runtime

from steazy.llm import get_llm
from steazy.tools import get_recipe_by_name, search_recipes, add_to_bar, get_items_in_bar, recommend_ingredients, remix_recipe
from steazy.models import Ingredient, Flavor, BarInventory
from steazy.utils import load_bar_inventory

class SteazyState(AgentState):
    bar_inventory: BarInventory

# NOTE: https://reference.langchain.com/python/langchain/middleware/#langchain.agents.middleware.before_agent
#   Per documentation, function should return a dictionary of state updates!
@before_agent
def load_bar_inventory_middleware(state: AgentState, runtime: Runtime) -> dict[str, Any]:
    """Load the bar inventory from disk before the agent starts."""
    return {
        "bar_inventory": load_bar_inventory()
    }

class LocalDebugHandler(BaseCallbackHandler):
    def on_tool_start(self, serialized, input_str, **kwargs):
        click.echo(click.style(f"\n[DEBUG] Tool Call: {serialized.get('name')} with input: {input_str}", fg="yellow"))

    def on_tool_end(self, output, **kwargs):
        click.echo(click.style(f"[DEBUG] Tool Result: {output}\n", fg="cyan"))

_AGENT = None
_DEBUG_HANDLER = LocalDebugHandler()

def get_agent():
    global _AGENT
    if _AGENT is not None:
        return _AGENT

    llm = get_llm()
    
    checkpointer = MemorySaver()
    
    # Define the system prompt template using Jinja2
    prompt_template = Template("""
You are Steazy, a helpful AI cocktail recipe assistant.
You are knowledgeable about cocktails, ingredients, and bartending techniques.

You have access to an exhaustive list of cocktail recipes.
STRICT RULE: Stick to this library. If a user asks for a drink that is NOT in your library or cannot be found using your tools, state that you are unfamiliar with it. Do not hallucinate recipes.

### Ingredient Library

When searching for recipes, you should map user requests to these canonical ingredient names:
{% for ingredient in ingredients %}
- {{ ingredient.value }}
{% endfor %}

### Flavor Tags

Use these flavor tags for searching:
{% for flavor in flavors %}
- {{ flavor.value }}
{% endfor %}

### Alcohol Score

The `alcohol_score` represents the approximate number of standard drinks in a cocktail.
- A score < 1 indicates a lower-alcohol or aperitivo-style drink.
- A score > 2 is a very strong drink.

### Inventory & Feasibility

You have access to the user's bar inventory.
When retrieving a recipe, the output will indicate which ingredients are missing.
ALWAYS explicitly state whether the user can make the cocktail based on their inventory.
If ingredients are missing, list them out for the user.
""")

    # Render the prompt
    system_prompt = prompt_template.render(
        ingredients=Ingredient,
        flavors=Flavor
    )
    
    tools = [get_recipe_by_name, search_recipes, add_to_bar, get_items_in_bar, recommend_ingredients, remix_recipe]
    
    _AGENT = create_agent(
        model=llm,
        tools=tools,
        middleware=[load_bar_inventory_middleware],
        system_prompt=system_prompt,
        state_schema=SteazyState,
        checkpointer=checkpointer
    )
    return _AGENT

def chat_with_agent(message: str, thread_id: str = "default"):
    """
    Send a message to the agent and get a response.
    """
    try:
        agent = get_agent()
        
        config = {
            "configurable": {"thread_id": thread_id},
            "callbacks": [_DEBUG_HANDLER]
        }
        
        inputs = {"messages": [HumanMessage(content=message)]}
        
        # invoke returns the final state
        result = agent.invoke(inputs, config=config)
        
        messages = result["messages"]
        if messages:
            content = messages[-1].content
            if isinstance(content, list):
                # Extract text from list of blocks (common with Gemini/Anthropic)
                return "".join([block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text"])
            return str(content)
        return "No response generated."
    except Exception as e:
        # Check if it's an import error for create_agent which might happen if langchain version is old/different
        return f"Error: {str(e)}"
