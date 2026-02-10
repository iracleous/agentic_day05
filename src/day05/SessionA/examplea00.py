from groq import Groq
import os
import dotenv
dotenv.load_dotenv()  # Load environment variables from .env file



client = Groq(api_key=os.getenv("GROQ_KEY"))

response = client.chat.completions.create(
    model=os.getenv("GROQ_MODEL"),
    messages=[
        {"role": "user", "content": "Hello! What is a Lakehouse?"}
    ],
)

print(response.choices[0].message.content)