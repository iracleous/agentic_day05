# Demonstrates a simple LangGraph workflow using Pydantic for state schema.
# --9--

from langgraph.graph import StateGraph, END
from pydantic import BaseModel
from typing import Optional

# Define the schema for the state
class MyState(BaseModel):
    input: str
    output: Optional[str] = None

# Define a simple agent function
def simple_node(state: MyState) -> MyState:
    return MyState(input=state.input, 
                   output=f"The capital of France is {state.input}!") # echo input to output

# Build the graph
workflow = StateGraph(state_schema=MyState)
workflow.add_node("greet", simple_node)
workflow.set_entry_point("greet")
workflow.add_edge("greet", END)

# Compile and run
graph = workflow.compile()
result = graph.invoke({"input": "Paris"})
print("Final result:", result)
print("Final result:", result["output"])

# Generate and save workflow visualization
graph.get_graph().draw_mermaid_png(output_file_path="graph.png")

