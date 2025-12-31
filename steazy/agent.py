from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
from steazy.llm import get_llm
from steazy.tools import get_recipe_by_name
import click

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
    
    system_prompt = "You are Steazy, a helpful AI cocktail recipe assistant. You are knowledgeable about cocktails, ingredients, and bartending techniques."
    
    tools = [get_recipe_by_name]
    
    _AGENT = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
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
