# Demonstrates a simple LangGraph workflow with a greeting tool and agent.
# --10--

from langgraph.graph import StateGraph, END
from pydantic import BaseModel
from langchain_core.tools import tool
from typing import Optional

# Defines the state schema for the workflow
class MyState(BaseModel):
    input: str
    output: Optional[str] = None

# LangChain tool that returns a greeting
@tool
def greet_tool(name: str) -> str:
    """Returns a greeting for the given name."""
    return f"Hello from the tool, {name}!"

# Node/Agent function that uses the greeting tool
def agent_with_tool(state: MyState) -> MyState:
    greeting = greet_tool.invoke(state.input)
    return MyState(input=state.input, output=greeting)

# Builds the workflow graph
workflow = StateGraph(state_schema=MyState)
workflow.add_node("greet", agent_with_tool)
workflow.set_entry_point("greet")
workflow.add_edge("greet", END)

# Compiles and runs the workflow graph
graph = workflow.compile()
result = graph.invoke({"input": "Alice"})
print("Final result:", result)

