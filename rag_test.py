import os
from google import genai
from dotenv import load_dotenv

from rag import (
    create_knowledge_base,
    retrieve_policy,
    generate_answer
)

load_dotenv()

client = genai.Client(
    api_key= os.getenv("GEMINI_API_KEY")

)

collection = create_knowledge_base()

question = input("Enter your concern: ")

policies = retrieve_policy(collection = collection, question= question)

response = generate_answer(client= client, question= question, policies= policies)

print("Retrieved Policy: ")
for policy in policies:
    print(policy)

print("Reply from LLM: ",response)
