from langchain_openai import AzureChatOpenAI
import dotenv
import os
dotenv.load_dotenv() 


llm = AzureChatOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_deployment=os.getenv("AZURE_OPENAI_MODEL"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
)
 
question = "Who are you?"
response = llm.invoke(question)
print("Question: ", question)
print("Model's Response:")
print(response.content)


# print(response)
