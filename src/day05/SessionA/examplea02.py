from langchain_openai import ChatOpenAI
import dotenv
import os
dotenv.load_dotenv() 
 

llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL"),  
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0,
        max_tokens=200
    )
 
question = "Who are you?"
response = llm.invoke(question)
print("Question: ", question)
print("Model's Response:")
print(response.content)


# print(response)
