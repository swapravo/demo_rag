import os

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

with open("knowledge.txt", "r", encoding="utf-8") as f:
    text = f.read()

chunk_size = 150

chunks = [
    text[i:i + chunk_size]
    for i in range(0, len(text), chunk_size)
]

response = client.embeddings.create(
    model="openai/text-embedding-3-small",
    input=chunks
)

embeddings = [item.embedding for item in response.data]

db = chromadb.PersistentClient(path="chroma_db")

# Start fresh so re-running doesn't duplicate chunks
if "knowledge" in [c.name for c in db.list_collections()]:
    db.delete_collection("knowledge")

collection = db.create_collection(
    name="knowledge",
    embedding_function=None,          # we supply OpenRouter embeddings ourselves
    metadata={"hnsw:space": "l2"},    # same distance metric as the old FAISS IndexFlatL2
)

collection.add(
    ids=[str(i) for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings,
)

print("Vector database created.")
print("Vectors stored:", collection.count())
