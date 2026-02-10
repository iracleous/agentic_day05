# Asynchronous Flow for Performance
# -- ChatOpenAI version --
# Day 06- Session D - Example 2

import asyncio
from pydantic import BaseModel
from typing import Optional

from dotenv import load_dotenv
from langgraph.graph import StateGraph
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
import os

# -----------------------------
# Environment
# -----------------------------
load_dotenv()

# -----------------------------
# State definition
# -----------------------------
class State(BaseModel):
    question: str
    answer: Optional[str] = None

# -----------------------------
# Async LLM (TRUE async)
# -----------------------------
llm = ChatOpenAI(
     model=os.getenv("OPENAI_MODEL"),  
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0,
        max_tokens=200
)

# -----------------------------
# Async graph node
# -----------------------------
async def generate_answer(state: State) -> State:
    response = await llm.ainvoke(
        [HumanMessage(content=state.question)]
    )

    return {
        "question": state.question,
        "answer": response.content,
    }

# -----------------------------
# Build LangGraph
# -----------------------------
graph = StateGraph(State)
graph.add_node("generate_answer", generate_answer)
graph.set_entry_point("generate_answer")
graph.set_finish_point("generate_answer")

app = graph.compile()

# -----------------------------
# Async execution
# -----------------------------
async def main():
    initial_state: State = {
        "question": "What is the capital of France?",
   
    }

    result = await app.ainvoke(initial_state)

    print("Question:", result["question"])
    print("Answer:", result["answer"])

# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    asyncio.run(main())
