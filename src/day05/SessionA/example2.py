# Uses LangGraph with an OpenAI LLM node to answer questions and visualize the workflow.

from langgraph.graph import StateGraph, END
from pydantic import BaseModel
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from typing import Optional


import os
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

# Define state schema
class MyState(BaseModel):
    input: str
    output: Optional[str] = None

# LLM setup
llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL_NAME"),
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_ENDPOINT"),
)

# Node that sends prompt to LLM and returns response
def llm_node(state: MyState) -> MyState:
    prompt = f"Answer this question: {state.input}"
    response = llm.invoke(prompt)
    return MyState(input=state.input, output=response.content)

# Define a simple agent function
def simple_node(state: MyState) -> MyState:
    return MyState(input=state.input, 
                   output=f"The capital of France is {state.input}!") # echo input to output

#meause execution time of the graph
import time
start = time.time()

# Build graph
workflow = StateGraph(state_schema=MyState)
workflow.add_node("simple", simple_node)
workflow.add_node("llm", llm_node)


workflow.set_entry_point("simple")
workflow.add_edge("simple", "llm")
workflow.add_edge("llm",  END)
graph = workflow.compile()

# Run test cases
inputs = [
    "What is the capital of France?",
    "What is the capital of Japan?"
]

for input_text in inputs:
    print(f"\nInput: {input_text}")
    result = graph.invoke({"input": input_text})
    print("Final result:", result)

# Generate and save workflow visualization
graph.get_graph().draw_mermaid_png(output_file_path="graph.png")

end = time.time()
print(f"\nExecution time: {end - start:.2f} seconds")
