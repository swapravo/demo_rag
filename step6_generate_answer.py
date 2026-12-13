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

context = "\n\n".join(retrieved)

prompt = f"""
Answer ONLY using the information below.

Context:

{context}

Question:

{question}
"""

answer = client.chat.completions.create(
    model="openai/gpt-4.1-mini",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

print("\nAnswer\n")
print(answer.choices[0].message.content)

