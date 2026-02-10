"""
Composable Agents (Agents as Tools) with LangGraph
-------------------------------------------------
• Research Agent
• Math Agent
• Writer Agent
• Coordinator Agent (uses others as tools)
"""

from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from langchain_core.tools import tool
from dotenv import load_dotenv
import os

# --------------------------------------------------
# 1. Environment setup
# --------------------------------------------------
load_dotenv()

# llm = AzureChatOpenAI(
#     azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
#     api_key=os.getenv("AZURE_OPENAI_API_KEY"),
#     azure_deployment=os.getenv("AZURE_OPENAI_MODEL"),
#     api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
#     temperature=0,
# )


llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL"),  
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0,
        max_tokens=200
    )

# --------------------------------------------------
# 2. Shared State Schema
# --------------------------------------------------
class AgentState(TypedDict):
    input: str
    result: str
    history: List[str]
    

# --------------------------------------------------
# 3. Specialized Agents (TOOLS)
# --------------------------------------------------

@tool
def research_agent(question: str) -> str:
    """Provides factual answers."""
    response = llm.invoke(
        f"You are a research agent. Answer concisely:\n{question}"
    )
    print("Research Agent response:", response.content)
    return response.content


@tool
def math_agent(question: str) -> str:
    """Solves mathematical problems step by step."""
    response = llm.invoke(
        f"You are a math agent. Solve step by step:\n{question}"
    )
    print("Math Agent response:", response.content)
    return response.content


@tool
def writer_agent(content: str) -> str:
    """Rewrites text professionally."""
    response = llm.invoke(
        f"You are a professional writer. Rewrite clearly:\n{content}"
    )
    print("Writer Agent response:", response.content)
    return response.content

# --------------------------------------------------
# 4. Coordinator Agent
# --------------------------------------------------
def coordinator_node(state: AgentState) -> AgentState:
    question = state["input"]

    decision_prompt = f"""
Decide which agent to use:
- research → facts
- math → calculations
- writer → rewriting

Question: {question}

Answer with ONE word only:
research | math | writer
"""

    decision = llm.invoke(decision_prompt).content.strip().lower()

    if decision == "math":
        tool_result = math_agent.invoke({"question": question})
    elif decision == "writer":
        tool_result = writer_agent.invoke({"content": question})
    else:
        tool_result = research_agent.invoke({"question": question})

    # Tool outputs may not be plain strings → normalize
    if isinstance(tool_result, dict):
        print("Tool returned a dict:", tool_result)
        result_text = next(iter(tool_result.values()))
    else:
        result_text = str(tool_result)

    return {
        "input": question,
        "result": result_text,
        "history": state["history"] + [
            f"User: {question}",
            f"Coordinator chose: {decision}",
            f"Result: {result_text}"
        ]
    }

# --------------------------------------------------
# 5. Build the LangGraph
# --------------------------------------------------
builder = StateGraph(AgentState)
builder.add_node("coordinator", coordinator_node)
builder.set_entry_point("coordinator")
builder.add_edge("coordinator", END)

graph = builder.compile()

# --------------------------------------------------
# 6. Run Examples
# --------------------------------------------------
if __name__ == "__main__":

    examples = [
        "What is the capital of Japan?",
        "What is 17 * 42?",
        "Rewrite this sentence professionally: this system is kinda slow"
    ]

    state: AgentState = {
        "input": "",
        "history": [],
        "result": ""
    }

    for i, question in enumerate(examples, 1):
        print(f"\n=== Example {i} ===")
        print("Question:", question)

        state["input"] = question
        state = graph.invoke(state)

        print("Answer:", state["result"])
