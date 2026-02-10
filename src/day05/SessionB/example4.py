# LangGraph workflow that routes input to greeting, 
# Wikipedia search, 
# or LLM response based on keywords.

from langgraph.graph import StateGraph, END
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from typing import Optional
from langchain_core.tools import tool
import wikipedia
import os
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

# Define the state schema used in the workflow
class MyState(BaseModel):
    input: str
    output: Optional[str] = None
    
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

# Node that uses the morning greeting tool
def morning_node(state: MyState) -> MyState:
    greeting = good_morning_tool.invoke(state.input)
    return MyState(input=state.input, output=greeting)

# Node that uses the night greeting tool
def night_node(state: MyState) -> MyState:
    greeting = good_night_tool.invoke(state.input)
    return MyState(input=state.input, output=greeting)

# Node that performs a Wikipedia search
def wiki_node(state: MyState) -> MyState:
    topic = state.input.replace("wiki:", "").strip()
    summary = wikipedia_search.invoke(topic)
    return MyState(input=state.input, output=summary)

# Setup the LLM with environment variables
llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL"),  
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0,
        max_tokens=200
    )


# Node that uses the LLM to answer questions
def llm_node(state: MyState) -> MyState:
    prompt = f"Answer this question: {state.input}"
    response = llm.invoke(prompt)
    return MyState(input=state.input, output=response.content)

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

# Build the LangGraph workflow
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

workflow.add_edge("morning", END)
workflow.add_edge("night", END)
workflow.add_edge("wiki", END)
workflow.add_edge("llm", END)

graph = workflow.compile()

# Run test cases to validate routing and output
inputs = [
    "morning Ann",
    "night Ann",
    "wiki: Athens",
    "What is the capital of Japan?"
]

for input_text in inputs:
    print(f"\nInput: {input_text}")
    result = graph.invoke({"input": input_text})
    print("Final result:", result)

graph.get_graph().draw_mermaid_png(output_file_path="graph.png")