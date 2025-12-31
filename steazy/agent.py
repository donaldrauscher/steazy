from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
from steazy.llm import get_llm

_AGENT = None

def get_agent():
    global _AGENT
    if _AGENT is not None:
        return _AGENT

    llm = get_llm()
    
    checkpointer = MemorySaver()
    
    system_prompt = "You are Steazy, a helpful AI cocktail recipe assistant. You are knowledgeable about cocktails, ingredients, and bartending techniques."
    
    _AGENT = create_agent(
        model=llm,
        tools=[],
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
        
        config = {"configurable": {"thread_id": thread_id}}
        
        inputs = {"messages": [HumanMessage(content=message)]}
        
        # invoke returns the final state
        result = agent.invoke(inputs, config=config)
        
        messages = result["messages"]
        if messages:
            return messages[-1].content
        return "No response generated."
    except Exception as e:
        # Check if it's an import error for create_agent which might happen if langchain version is old/different
        return f"Error: {str(e)}"
