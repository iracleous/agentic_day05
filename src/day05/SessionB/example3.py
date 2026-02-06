# LangGraph workflow using a Wikipedia search tool to summarize topics.

import wikipedia
from langgraph.graph import StateGraph, END
from pydantic import BaseModel
from langchain_core.tools import tool
from typing import Optional

# Define the state schema
class MyState(BaseModel):
    input: str
    output: Optional[str] = None

# Define the Wikipedia search tool
@tool
def wikipedia_search(topic: str) -> str:
    """Searches Wikipedia and returns a short summary of the topic."""
    try:
        return wikipedia.summary(topic, sentences=2)
    except Exception as e:
        return f"Error: {str(e)}"

# Define an agent that uses the Wikipedia tool
def wiki_node(state: MyState) -> MyState:
    summary = wikipedia_search.invoke(state.input)
    return MyState(input=state.input, output=summary)

# Build the graph
workflow = StateGraph(state_schema=MyState)
workflow.add_node("wiki", wiki_node)
workflow.set_entry_point("wiki")
workflow.add_edge("wiki", END)

# Compile and run
graph = workflow.compile()

# Test it
result = graph.invoke({"input": "Athens"})
print("Final result:", result)

graph.get_graph().draw_mermaid_png(output_file_path="graph.png")