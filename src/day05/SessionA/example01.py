from langchain_openai import AzureChatOpenAI
import dotenv
import os
dotenv.load_dotenv() 

model = AzureChatOpenAI(
    azure_endpoint=os.getenv("OPENAI_ENDPOINT"),
    api_key=os.getenv("OPENAI_API_KEY"),
    azure_deployment=os.getenv("OPENAI_MODEL_NAME"),
    api_version=os.getenv("OPENAI_API_VERSION"),
)
 
question = "Who are you?"
response = model.invoke(question)
print("Question: ", question)
print("Model's Response:")
print(response.content)


# print(response)
