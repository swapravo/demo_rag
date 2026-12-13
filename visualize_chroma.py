"""
visualize_chroma.py — Interactive map of the vectors in chroma_db/
==================================================================
Reads every chunk + embedding from the "knowledge" collection, projects the
1536-dim vectors to 2D with t-SNE, and writes a self-contained chroma_viz.html.

Usage:
    python visualize_chroma.py
    python visualize_chroma.py --query "How much annual leave do I get?"

With --query the question is embedded through OpenRouter, placed on the map,
and its top-3 retrieved chunks (the same retrieval step6 does) are highlighted.
"""

import argparse
import json
import os
import re
import webbrowser
from pathlib import Path

import chromadb
import numpy as np
from sklearn.manifold import TSNE

CHROMA_PATH = "chroma_db"
COLLECTION = "knowledge"
KNOWLEDGE_FILE = "knowledge.txt"
OUTPUT_FILE = "chroma_viz.html"
CHUNK_SIZE = 150      # must match step4_build_vector_store.py
TOP_K = 3             # must match step5/step6
NEIGHBOURS = 5        # nearest chunks listed in the detail panel

# Top-level policy sections grouped into themes, by section number
THEMES = [
    ("Employment & hours",       set(range(1, 6))),
    ("Pay & equity",             {6}),
    ("Leave",                    set(range(7, 18)) | {"C"}),
    ("Expenses & equipment",     set(range(18, 22)) | {33, "B"}),
    ("Conduct & performance",    set(range(22, 26)) | set(range(30, 33)) | {34, 35}),
    ("Data, security & IP",      set(range(26, 30))),
    ("Wellbeing & family",       {36, 37}),
    ("Joining, leaving & admin", set(range(38, 45)) | {"A"}),
]


def load_collection():
    db = chromadb.PersistentClient(path=CHROMA_PATH)
    col = db.get_collection(COLLECTION, embedding_function=None)
    data = col.get(include=["documents", "embeddings"])
    order = np.argsort([int(i) for i in data["ids"]])
    ids = [data["ids"][i] for i in order]
    docs = [data["documents"][i] for i in order]
    embs = np.array([data["embeddings"][i] for i in order], dtype="float32")
    return col, ids, docs, embs


def section_lookup():
    """Return a function mapping a character offset in knowledge.txt to
    (top-level section title, sub-heading, theme)."""
    text = Path(KNOWLEDGE_FILE).read_text(encoding="utf-8")
    headings = []   # (offset, level, title)
    offset = 0
    for line in text.splitlines(keepends=True):
        m = re.match(r"^(#{1,3}) (.+)", line)
        if m:
            headings.append((offset, len(m.group(1)), m.group(2).strip()))
        offset += len(line)

    def theme_for(title):
        m = re.match(r"(\d+)\.", title) or re.match(r"Appendix ([A-Z])", title)
        if not m:
            return THEMES[0][0]           # document title / preamble
        key = int(m.group(1)) if m.group(1).isdigit() else m.group(1)
        for name, members in THEMES:
            if key in members:
                return name
        return THEMES[-1][0]

    def lookup(pos):
        top, sub = headings[0][2], ""
        for off, level, title in headings:
            if off > pos:
                break
            if level == 1:
                top, sub = title, ""
            else:
                sub = title
        return top, sub, theme_for(top)

    return lookup


def embed_query(question):
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )
    resp = client.embeddings.create(
        model="openai/text-embedding-3-small", input=question
    )
    return np.array(resp.data[0].embedding, dtype="float32")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--query", help="question to embed and place on the map")
    ap.add_argument("--no-open", action="store_true", help="don't open the browser")
    args = ap.parse_args()

    col, ids, docs, embs = load_collection()
    lookup = section_lookup()

    # Pairwise L2 distances in the full 1536-dim space (what retrieval uses)
    sq = (embs ** 2).sum(1)
    dist = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * embs @ embs.T, 0))

    query = None
    points = embs
    if args.query:
        q_emb = embed_query(args.query)
        res = col.query(query_embeddings=[q_emb.tolist()], n_results=TOP_K,
                        include=["distances"])
        query = {
            "text": args.query,
            "hits": [int(i) for i in res["ids"][0]],
            "dists": [round(float(d), 4) for d in res["distances"][0]],
        }
        points = np.vstack([embs, q_emb])

    xy = TSNE(n_components=2, perplexity=15, init="pca", random_state=42,
              metric="euclidean").fit_transform(points)
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))   # normalise to 0..1

    chunks = []
    for n, (cid, doc) in enumerate(zip(ids, docs)):
        top, sub, theme = lookup(int(cid) * CHUNK_SIZE)
        nn = [int(j) for j in np.argsort(dist[n]) if j != n][:NEIGHBOURS]
        chunks.append({
            "id": int(cid),
            "x": round(float(xy[n, 0]), 4),
            "y": round(float(xy[n, 1]), 4),
            "section": top,
            "sub": sub,
            "theme": theme,
            "text": doc,
            "nn": nn,
            "nnd": [round(float(dist[n, j]), 4) for j in nn],
        })
    if query:
        query["x"] = round(float(xy[-1, 0]), 4)
        query["y"] = round(float(xy[-1, 1]), 4)

    payload = {
        "collection": COLLECTION,
        "dim": int(embs.shape[1]),
        "chunkSize": CHUNK_SIZE,
        "topK": TOP_K,
        "themes": [t[0] for t in THEMES],
        "chunks": chunks,
        "query": query,
    }
    # Escape "<" so chunk text can never close the <script> tag
    data_json = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    html = Path(__file__).with_name("chroma_viz_template.html").read_text(encoding="utf-8")
    Path(OUTPUT_FILE).write_text(html.replace("__DATA__", data_json), encoding="utf-8")

    print(f"Wrote {OUTPUT_FILE}: {len(chunks)} chunks"
          + (f", query placed with top-{TOP_K} hits {query['hits']}" if query else ""))
    if not args.no_open:
        webbrowser.open(Path(OUTPUT_FILE).resolve().as_uri())


if __name__ == "__main__":
    main()
