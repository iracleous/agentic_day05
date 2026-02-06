# LangGraph workflow with MemorySaver persistence, 
# enabling stateful conversations across sessions.

from langgraph.graph import StateGraph, END
from pydantic import BaseModel
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from typing import Optional, List
import wikipedia
import os
from dotenv import load_dotenv

# Import MemorySaver for in-memory state persistence
from langgraph.checkpoint.memory import MemorySaver

@tool
def good_morning_tool(name: str) -> str:
    """Returns a good morning greeting."""
    return f"Good morning, {name}!"

# Tool that returns a good night greeting
@tool
def good_night_tool(name: str) -> str:
    """Returns a good night greeting."""
    return f"Good night, {name}!"

# Tool that searches Wikipedia and returns a short summary
@tool
def wikipedia_search(topic: str) -> str:
    """Searches Wikipedia for a given topic and returns a brief summary."""
    try:
        return wikipedia.summary(topic, sentences=2)
    except Exception as e:
        return f"Error: {str(e)}"


# Load environment variables from .env file
load_dotenv()

# Define the state schema with input, output, and conversation history
class MyState(BaseModel):
    input: str
    output: Optional[str] = None
    history: List[str] = []

@tool
def good_morning_tool(name: str) -> str:
    """Returns a good morning greeting."""
    return f"Good morning, {name}!"

# Tool that returns a good night greeting
@tool
def good_night_tool(name: str) -> str:
    """Returns a good night greeting."""
    return f"Good night, {name}!"

# Tool that searches Wikipedia and returns a short summary
@tool
def wikipedia_search(topic: str) -> str:
    """Searches Wikipedia for a given topic and returns a brief summary."""
    try:
        return wikipedia.summary(topic, sentences=2)
    except Exception as e:
        return f"Error: {str(e)}"

# Node that uses the morning greeting tool and updates history
def morning_node(state: MyState) -> MyState:
    greeting = good_morning_tool.invoke(state.input)
    return MyState(input=state.input, output=greeting, history=state.history + [greeting])

# Node that uses the night greeting tool and updates history
def night_node(state: MyState) -> MyState:
    greeting = good_night_tool.invoke(state.input)
    return MyState(input=state.input, output=greeting, history=state.history + [greeting])

# Node that performs a Wikipedia search and updates history
def wiki_node(state: MyState) -> MyState:
    topic = state.input.replace("wiki:", "").strip()
    summary = wikipedia_search.invoke(topic)
    return MyState(input=state.input, output=summary, history=state.history + [summary])

# Setup the LLM with environment variables
llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL_NAME", "gpt-4-turbo"),
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_ENDPOINT"),
    temperature=0
)

# Node that uses the LLM to answer questions and updates history
def llm_node(state: MyState) -> MyState:
    history_text = "\n".join(state.history)
    prompt = f"Conversation so far:\n{history_text}\n\nUser asked: {state.input}"
    response = llm.invoke(prompt)
    return MyState(input=state.input, output=response.content, history=state.history + [response.content])

# Router node that simply passes the state
def router_node(state: MyState) -> MyState:
    return state

# Determines which node to route to based on input text
def route_decision(state: MyState) -> str:
    input_text = state.input.lower()
    if "morning" in input_text:
        return "morning"
    elif "night" in input_text:
        return "night"
    elif input_text.startswith("wiki:"):
        return "wiki"
    else:
        return "llm"

# Build the LangGraph workflow and add nodes
workflow = StateGraph(state_schema=MyState)
workflow.add_node("router", router_node)
workflow.add_node("morning", morning_node)
workflow.add_node("night", night_node)
workflow.add_node("wiki", wiki_node)
workflow.add_node("llm", llm_node)

workflow.set_entry_point("router")
workflow.add_conditional_edges("router", route_decision, {
    "morning": "morning",
    "night": "night",
    "wiki": "wiki",
    "llm": "llm"
})

# All agents terminate after producing output
workflow.add_edge("morning", END)
workflow.add_edge("night", END)
workflow.add_edge("wiki", END)
workflow.add_edge("llm", END)

# Compile the graph with MemorySaver for persistence
memory = MemorySaver()
graph = workflow.compile(checkpointer=memory)

# Run test cases using a persistent thread_id
inputs = [
    "morning Ann",
    "night Ann",
    "wiki: Athens",
    "What is the capital of Japan?"
]

# Use a fixed thread_id to persist state across invocations
config = {"configurable": {"thread_id": "session-d-thread-1"}}

for input_text in inputs:
    print(f"\nInput: {input_text}")
    result = graph.invoke({"input": input_text}, config=config)
    state = MyState(**result)
    print("Final result:", state.output)

# Retrieve the saved state from MemorySaver
snapshot = graph.get_state(config)
loaded_state = MyState(**snapshot.values)
print("\n=== Loaded state from checkpointer ===")
print("Conversation history:", loaded_state.history)

# Continue the conversation using the same thread_id
next_turn = graph.invoke({"input": "Please continue from where we left off."}, config=config)
continued_state = MyState(**next_turn)
print(continued_state.output)

