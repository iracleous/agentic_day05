import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint

# Load env vars
load_dotenv()

# Create LLM (SYNC ONLY)
llm = HuggingFaceEndpoint(
    repo_id="google/flan-t5-base",  # safe text2text model
    temperature=0.3,
    max_new_tokens=100,
)

# Simple call
response = llm.invoke("What is the capital of France?")

print("Answer:", response)

