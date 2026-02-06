# LangGraph workflow with conditional routing between morning and night greeting tools.

from langgraph.graph import StateGraph, END
from pydantic import BaseModel
from langchain_core.tools import tool
from typing import Optional

# Define the state schema
class MyState(BaseModel):
    input: str
    output: Optional[str] = None

# Define two simple tools
@tool
def good_morning_tool(name: str) -> str:
    """Returns a good morning greeting."""
    return f"Good morning, {name}!"

@tool
def good_night_tool(name: str) -> str:
    """Returns a good night greeting."""
    return f"Good night, {name}!"

# Define two agent nodes
def morning_node(state: MyState) -> MyState:
    greeting = good_morning_tool.invoke(state.input)
    return MyState(input=state.input, output=greeting)

def night_node(state: MyState) -> MyState:
    greeting = good_night_tool.invoke(state.input)
    return MyState(input=state.input, output=greeting)

# Router node: just passes state through
def router_node(state: MyState) -> MyState:
    return state

# Routing function: returns label based on input
def route_decision(state: MyState) -> str:
    if "morning" in state.input.lower():
        return "morning"
    else:
        return "night"

# Build the graph
workflow = StateGraph(state_schema=MyState)

workflow.add_node("router", router_node) # in order to have a starting point
workflow.add_node("morning", morning_node)
workflow.add_node("night", night_node)

workflow.set_entry_point("router")

# Conditional routing
workflow.add_conditional_edges("router", route_decision, {
    "morning": "morning",
    "night": "night"
})

workflow.add_edge("morning", END)
workflow.add_edge("night", END)

# Compile and run
graph = workflow.compile()

# Test both cases
print("\nMorning Test")
result1 = graph.invoke({"input": "morning Ann"})
print("Final result:", result1)

print("\nNight Test")
result2 = graph.invoke({"input": "night Ann"})
print("Final result:", result2)

# Generate and save workflow visualization
graph.get_graph().draw_mermaid_png(output_file_path="graph.png")
