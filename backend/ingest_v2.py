"""
Ingest structured JSON data into ChromaDB.
Reads JSON files from structured_data/ → creates section chunks + Q&A pair chunks.

Usage:
    cd backend && python ingest_v2.py
"""

import os
import re
import sys
import json
import hashlib

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from openai import OpenAI
import chromadb

from config import (
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION,
    STRUCTURED_DATA_DIR,
)

client = OpenAI(api_key=OPENAI_API_KEY)


def get_embeddings_batch(texts: list[str], batch_size: int = 100) -> list[list[float]]:
    """Get embeddings for multiple texts in batches."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(input=batch, model=EMBEDDING_MODEL)
        all_embeddings.extend([d.embedding for d in response.data])
        print(f"  Embedded batch {i // batch_size + 1}/{(len(texts) - 1) // batch_size + 1}")
    return all_embeddings


def build_section_text(title: str, section: dict) -> str:
    """Build embedding text for a section chunk."""
    parts = [f"[{title}]"]

    sec_num = section.get("section_number", "")
    if sec_num:
        parts.append(sec_num)

    sec_title = section.get("section_title", "")
    if sec_title:
        parts.append(sec_title)

    content = section.get("content_cleaned", "")
    if content:
        parts.append(content)

    # Append key_facts as summary line
    key_facts = section.get("key_facts", [])
    if key_facts:
        parts.append("สรุป: " + " | ".join(key_facts))

    # Append amounts for numeric matching
    amounts = section.get("amounts", [])
    if amounts:
        amount_strs = []
        for a in amounts:
            desc = a.get("description", "")
            val = a.get("value", "")
            unit = a.get("unit", "")
            amount_strs.append(f"{desc}: {val} {unit}".strip())
        if amount_strs:
            parts.append("ตัวเลขสำคัญ: " + " | ".join(amount_strs))

    return "\n".join(parts)


def build_qa_text(title: str, qa: dict) -> str:
    """Build embedding text for a Q&A pair chunk."""
    parts = [f"[{title}]"]
    parts.append(f"คำถาม: {qa.get('question', '')}")
    parts.append(f"คำตอบ: {qa.get('answer', '')}")
    return "\n".join(parts)


def load_structured_data() -> list[dict]:
    """Load all JSON files from structured_data directory."""
    json_files = []
    for f in sorted(os.listdir(STRUCTURED_DATA_DIR)):
        if f.endswith(".json"):
            path = os.path.join(STRUCTURED_DATA_DIR, f)
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
                data["_filename"] = f
                json_files.append(data)
    return json_files


def ingest_v2():
    """Main v2 ingestion pipeline from structured JSON."""

    print("=== Step 1: Loading structured data ===")
    docs = load_structured_data()

    if not docs:
        print(f"No JSON files found in {STRUCTURED_DATA_DIR}")
        return

    print(f"Loaded {len(docs)} documents")

    # Step 2: Build chunks
    print("\n=== Step 2: Building chunks ===")
    all_texts = []
    all_metadatas = []
    all_ids = []

    for doc in docs:
        source_name = os.path.splitext(doc["_filename"])[0]
        title = doc.get("title", source_name)
        reg_num = doc.get("regulation_number") or ""
        reg_type = doc.get("regulation_type") or ""

        # Section chunks
        for si, section in enumerate(doc.get("sections", [])):
            text = build_section_text(title, section)
            if len(text.strip()) < 50:
                continue

            sec_id = section.get("section_id", "")
            chunk_id = hashlib.md5(f"section_{source_name}_{sec_id}_{si}".encode()).hexdigest()

            metadata = {
                "source": source_name,
                "regulation_number": reg_num,
                "regulation_type": reg_type,
                "section_number": section.get("section_number", ""),
                "section_type": section.get("section_type", "general"),
                "page_start": section.get("page_start", 0),
                "page_end": section.get("page_end", 0),
                "chunk_type": "section",
            }

            all_texts.append(text)
            all_metadatas.append(metadata)
            all_ids.append(chunk_id)

        # Q&A pair chunks
        for j, qa in enumerate(doc.get("qa_pairs", [])):
            text = build_qa_text(title, qa)
            if len(text.strip()) < 30:
                continue

            chunk_id = hashlib.md5(f"qa_{source_name}_{j}".encode()).hexdigest()

            metadata = {
                "source": source_name,
                "regulation_number": reg_num,
                "regulation_type": reg_type,
                "section_ref": qa.get("section_ref", ""),
                "question_type": qa.get("question_type", ""),
                "chunk_type": "qa_pair",
                # Store Q&A in metadata for display in build_prompt
                "question": qa.get("question", ""),
                "answer": qa.get("answer", ""),
            }

            all_texts.append(text)
            all_metadatas.append(metadata)
            all_ids.append(chunk_id)

    # Deduplicate by chunk_id
    seen_ids = set()
    deduped = []
    for i, cid in enumerate(all_ids):
        if cid not in seen_ids:
            seen_ids.add(cid)
            deduped.append(i)
    if len(deduped) < len(all_ids):
        print(f"Removed {len(all_ids) - len(deduped)} duplicate chunks")
        all_texts = [all_texts[i] for i in deduped]
        all_metadatas = [all_metadatas[i] for i in deduped]
        all_ids = [all_ids[i] for i in deduped]

    n_sections = sum(1 for m in all_metadatas if m["chunk_type"] == "section")
    n_qa = sum(1 for m in all_metadatas if m["chunk_type"] == "qa_pair")
    print(f"Total chunks: {len(all_texts)} (sections: {n_sections}, Q&A pairs: {n_qa})")

    if not all_texts:
        print("No chunks to ingest!")
        return

    # Step 3: Create embeddings
    print("\n=== Step 3: Creating embeddings ===")
    embeddings = get_embeddings_batch(all_texts)

    # Step 4: Store in ChromaDB
    print("\n=== Step 4: Storing in ChromaDB ===")
    os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

    # Delete existing collection
    try:
        chroma_client.delete_collection(CHROMA_COLLECTION)
        print(f"  Deleted existing collection '{CHROMA_COLLECTION}'")
    except Exception:
        pass

    collection = chroma_client.get_or_create_collection(
        name=CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    # Add in batches
    batch_size = 500
    for i in range(0, len(all_texts), batch_size):
        end = min(i + batch_size, len(all_texts))
        collection.add(
            ids=all_ids[i:end],
            embeddings=embeddings[i:end],
            documents=all_texts[i:end],
            metadatas=all_metadatas[i:end],
        )
        print(f"  Added batch {i // batch_size + 1}/{(len(all_texts) - 1) // batch_size + 1}")

    print(f"\nDone! Collection '{CHROMA_COLLECTION}' has {collection.count()} documents.")
    print(f"  Sections: {n_sections}")
    print(f"  Q&A pairs: {n_qa}")


if __name__ == "__main__":
    ingest_v2()
