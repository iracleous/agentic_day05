Libraries

langgraph pydantic typing langchain_core langchain_openai dotenv wikipedia


Day05

Introduction to LangGraph
- Core LangGraph concepts: State, Nodes, and Edges
- Building a basic, linear graph
- Adding Conditional Logic
- Graph with AI Integration

Implementing Agentic Tools
- Defining and using Tools with the @tool decorator
- Understanding how LLMs perform tool calling
- Testing tools in isolation

Managing State & Memory (Re-entrancy)
- Implementing a conversational loop (cycle)
- Using the graph's State to manage conversation history
- Understanding the concept of re-entrancy


Day 06

Persistence with Checkpointers
- The importance of persistent state in real applications
- Introduction to LangGraph Checkpointers
- Using MemorySaver to save and load conversation state

Composable Agents (Agents as Tools)
- The concept of agents as tools
- Designing specialized worker agents
- Packaging a whole agent to be used as a single tool

Building Recursive & Hierarchical Agents
- Designing a primary manager agent that delegates tasks
- Implementing a recursive agent workflow
- Solving complex problems by breaking them down

Asynchronous Flow for Performance
- Synchronous vs. Asynchronous programming concepts
- Using async methods in LangChain
- Converting a LangGraph to run asynchronously