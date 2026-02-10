# Introduction to LangSmith
# --16-1-

#give an example to langsmith with a simple workflow that has a router node and 4 other nodes (morning, night, wiki, llm) and the router node routes to the other nodes based on the input text. The morning and night nodes should return a simple greeting, the wiki node should perform a search based on the input text, and the llm node should return a response based on the conversation history. The workflow should be re-entrant, meaning it can be called multiple times while maintaining state across calls.



from langsmith import traceable
from langchain_openai import AzureChatOpenAI, ChatOpenAI

import dotenv
import os
dotenv.load_dotenv() 

# llm = AzureChatOpenAI(
#     azure_endpoint=os.getenv("OPENAI_ENDPOINT"),
#     api_key=os.getenv("OPENAI_API_KEY"),
#     azure_deployment=os.getenv("OPENAI_MODEL_NAME"),
#     api_version=os.getenv("OPENAI_API_VERSION"),
# )

llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL"),  
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0,
        max_tokens=200
    )


@traceable(name="summarize_text")
def summarize(text: str) -> str:
    return llm.invoke(text).content


result = summarize(
    "LangSmith provides observability for LLM-powered applications."
)

print(result)