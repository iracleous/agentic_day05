import operator
from typing import TypedDict, List
from typing_extensions import Annotated

from langgraph.graph import StateGraph, END
from langchain_openai import AzureChatOpenAI, ChatOpenAI
import os
import dotenv

import time

dotenv.load_dotenv()

# --------------------------------------------------
# 1. LLM setup (async-capable)
# --------------------------------------------------
llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL"),  
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0,
        max_tokens=200
    )


# --------------------------------------------------
# 2. Graph state definition
# --------------------------------------------------
class GraphState(TypedDict):
    question: str
    answers: Annotated[ List[str], operator.add ]  # This allows us to easily append answers in parallel nodes
    final_answer: str

# --------------------------------------------------
# 3. Parallel worker nodes
# --------------------------------------------------
def expert_1(state: GraphState)->GraphState:
    response = llm.invoke(
        f"Answer concisely:\n{state['question']}"
    )
    print(f"Expert 1 response: {response.content}")
    return {"answers": state["answers"] + [f"Expert 1: {response.content}"]}

def expert_2(state: GraphState)->GraphState:
    response = llm.invoke(
        f"Give a technical answer:\n{state['question']}"
    )
    print(f"Expert 2 response: {response.content}")
    return {"answers": state["answers"] + [f"Expert 2: {response.content}"]}

def expert_3(state: GraphState)->GraphState:
    response =  llm.invoke(
        f"Explain simply for beginners:\n{state['question']}"
    )
    print(f"Expert 3 response: {response.content}")
    return {"answers": state["answers"] + [f"Expert 3: {response.content}"]}

# --------------------------------------------------
# 4. Fan-in aggregation node
# --------------------------------------------------
def aggregator(state: GraphState):
    combined = "\n\n".join(state["answers"])
    final = llm.invoke(
        f"Combine the following answers into one high-quality response:\n\n{combined}"
    )
    return {"final_answer": final.content}

# --------------------------------------------------
# 5. Build the graph
# --------------------------------------------------
graph = StateGraph(GraphState)

graph.add_node("expert_1", expert_1)
graph.add_node("expert_2", expert_2)
graph.add_node("expert_3", expert_3)
graph.add_node("aggregator", aggregator)

# # Fan-out
# graph.set_entry_point("expert_1")
# graph.add_edge("expert_1", "expert_2")
# graph.add_edge("expert_1", "expert_3")

# # Fan-in
# graph.add_edge("expert_2", "aggregator")
# graph.add_edge("expert_3", "aggregator")

graph.set_entry_point("expert_1")
graph.set_entry_point("expert_2")
graph.set_entry_point("expert_3")

graph.add_edge("expert_1", "aggregator")

# Fan-in
graph.add_edge("expert_2", "aggregator")
graph.add_edge("expert_3", "aggregator")


graph.add_edge("aggregator", END)

app = graph.compile()
app.get_graph().draw_mermaid_png(output_file_path="graph.png") 


# --------------------------------------------------
# 6. Run asynchronously
# --------------------------------------------------
start = time.time()
result =  app.invoke({
        "question": "What is LangGraph used for?",
        "answers": [],
        "final_answer": "",
    })

print("\nFINAL ANSWER:\n")
print(result["final_answer"])
end = time.time()
print(f"\nExecution time: {end - start:.2f} seconds")
