import os

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

db = chromadb.PersistentClient(path="chroma_db")
collection = db.get_collection("knowledge", embedding_function=None)

question = input("Question: ")

response = client.embeddings.create(
    model="openai/text-embedding-3-small",
    input=question
)

results = collection.query(
    query_embeddings=[response.data[0].embedding],
    n_results=3
)

retrieved = results["documents"][0]

print("\nRetrieved Chunks\n")

for chunk in retrieved:
    print("-" * 50)
    print(chunk)

