# LangGraph workflow with RE-ENTRANT state and FULL conversation history
# Manual Example
# --11--


from langgraph.graph import StateGraph, END
from pydantic import BaseModel
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from typing import Optional, List
from dotenv import load_dotenv
import wikipedia
import os

# Load environment variables from .env file
load_dotenv()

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



# Define the state schema - history stores the complete conversation
class MyState(BaseModel):
    input: str
    output: Optional[str] = None
    history: List[str] = []  # Full conversation context for re-entrance


# Node that uses the morning greeting tool (no history update needed here)
def morning_node(state: MyState) -> MyState:
    greeting = good_morning_tool.invoke(state.input)
    return MyState(input=state.input, output=greeting, history=state.history)


# Node that uses the night greeting tool (no history update needed here)
def night_node(state: MyState) -> MyState:
    greeting = good_night_tool.invoke(state.input)
    print(f"[NIGHT NODE] Generated greeting: {greeting}")
    return MyState(input=state.input, output=greeting, history=state.history)


# Node that performs a Wikipedia search (no history update needed here)
def wiki_node(state: MyState) -> MyState:
    topic = state.input.replace("wiki:", "").strip()
    summary = wikipedia_search.invoke(topic)
    print(f"[WIKI NODE] Searched for: {topic}")
    return MyState(input=state.input, output=summary, history=state.history)


# Setup the LLM with environment variables
llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL"),  
        api_key=os.getenv("OPENAI_API_KEY"),
        
        temperature=0,
        max_tokens=200
    )


# Node that uses the LLM with FULL CONVERSATION CONTEXT and updates history
def llm_node(state: MyState) -> MyState:
    print(f"[LLM NODE] Current history length: {len(state.history)}")

    # Build comprehensive conversation context
    if state.history:
        history_text = "\n".join([f"- {item}" for item in state.history])
        prompt = f"""
        Previous conversation: {history_text}
        Current user question: {state.input}
        Please answer considering the full conversation context above.
        """
        print(f"[LLM NODE] Using conversation context with {len(state.history)} previous interactions")
    else:
        prompt = f"User question: {state.input}"
        print("[LLM NODE] No previous context - first interaction")

    response = llm.invoke(prompt)
    print(f"[LLM NODE] Generated response: {response.content[:100]}...")

    # Only LLM node updates history with both input and response for full context
    updated_history = state.history + [
        f"User: {state.input}",
        f"Assistant: {response.content}",
    ]
    return MyState(input=state.input, output=response.content, history=updated_history)


# Router node that simply passes the state
def router_node(state: MyState) -> MyState:
    return state


# Determines which node to route to based on input text
def route_decision(state: MyState) -> str:
    input_text = state.input.lower()
    print(f"[ROUTER] Analyzing input: '{input_text}'")

    if "morning" in input_text:
        print("[ROUTER] → Routing to MORNING node")
        return "morning"
    elif "night" in input_text:
        print("[ROUTER] → Routing to NIGHT node")
        return "night"
    elif input_text.startswith("wiki:"):
        print("[ROUTER] → Routing to WIKI node")
        return "wiki"
    else:
        print("[ROUTER] → Routing to LLM node (default)")
        return "llm"


# Build the LangGraph workflow
workflow = StateGraph(state_schema=MyState)

workflow.add_node("router", router_node)
workflow.add_node("morning", morning_node)  # Simple greeting - no history update
workflow.add_node("night", night_node)  # Simple greeting - no history update
workflow.add_node("wiki", wiki_node)  # Simple search - no history update
workflow.add_node("llm", llm_node)  # Context-aware - updates history

workflow.set_entry_point("router")
workflow.add_conditional_edges(
    "router",
    route_decision,
    {"morning": "morning",
      "night": "night", 
      "wiki": "wiki", 
      "llm": "llm"},
)

# All nodes terminate after execution
workflow.add_edge("morning", END)
workflow.add_edge("night", END)
workflow.add_edge("wiki", END)
workflow.add_edge("llm", END)

graph = workflow.compile()

# RE-ENTRANT workflow execution - maintains state across multiple calls
inputs = [
    "morning Ann",
    "night Bob",
    "wiki: Greece",
    "What countries were mentioned in our conversation?",
    "What greetings did I give earlier?",
]

# Initialize persistent state for re-entrant execution
print("Starting re-entrance conversation...")
state = MyState(input="", history=[])

for i, input_text in enumerate(inputs, 1):
    print(f"\nTurn {i}: {input_text}")
    print(f"State before execution - History length: {len(state.history)}")

    # Pass current state to graph - this enables re-entrance
    result = graph.invoke({"input": input_text, "history": state.history})

    # Update state with result - maintains continuity for next execution
    state = MyState(**result)

    print(f"Final result: {state.output}")
    print(f"Updated history length: {len(state.history)}")
    if state.history:
        print("Last few history entries:")
        for entry in state.history[-2:]:
            print(f"  > {entry}")

print(f"\nFinal State - Total history entries: {len(state.history)} ===")
print("Complete conversation history:")
for i, entry in enumerate(state.history, 1):
    print(f"{i}. {entry}")


graph.get_graph().draw_mermaid_png(output_file_path="graph.png")    
