"""
Data ingestion pipeline:
1. Unzip PDF files
2. Extract text from PDFs
3. Chunk text (section-aware)
4. Create embeddings and store in ChromaDB
"""

import os
import re
import sys
import zipfile
import hashlib

# Fix Windows console encoding for Thai text
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from pypdf import PdfReader
from openai import OpenAI
import chromadb

from config import (
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    MIN_CHUNK_SIZE,
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION,
    PDF_DIR,
    ZIP_PATH,
)

client = OpenAI(api_key=OPENAI_API_KEY)

# Section markers for Thai legal/regulatory documents
SECTION_PATTERN = re.compile(
    r'^(?:'
    r'ข้อ\s*\d|'
    r'มาตรา\s*\d|'
    r'หมวด(?:ที่)?\s*\d|'
    r'ส่วนที่\s*\d|'
    r'บทที่\s*\d|'
    r'ภาค(?:ที่)?\s*\d|'
    r'ประกาศ|'
    r'ระเบียบ|'
    r'คำสั่ง'
    r')',
    re.MULTILINE,
)


def unzip_pdfs():
    """Extract ZIP file to data/pdfs/ directory."""
    if not os.path.exists(ZIP_PATH):
        print(f"ZIP file not found: {ZIP_PATH}")
        return

    os.makedirs(PDF_DIR, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(PDF_DIR)
    print(f"Extracted ZIP to {PDF_DIR}")


def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    """Extract text from a PDF file, returning list of {page, text}."""
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            pages.append({"page": i + 1, "text": text.strip()})
    return pages


def is_meaningful_text(text: str, min_ratio: float = 0.3) -> bool:
    """Check if text has enough meaningful Thai/alphanumeric content (not just dots/symbols)."""
    meaningful = re.findall(r'[\u0E00-\u0E7Fa-zA-Z0-9]', text)
    return len(meaningful) / max(len(text), 1) >= min_ratio


def chunk_text_section_aware(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    min_chunk_size: int = MIN_CHUNK_SIZE,
) -> list[str]:
    """Split text by section markers, then by paragraphs as fallback."""
    # Find section boundaries
    splits = list(SECTION_PATTERN.finditer(text))

    if len(splits) >= 2:
        # Split at section markers
        sections = []
        for i, match in enumerate(splits):
            start = match.start()
            end = splits[i + 1].start() if i + 1 < len(splits) else len(text)
            section = text[start:end].strip()
            if section:
                sections.append(section)

        # Add text before first section marker if any
        if splits[0].start() > 0:
            prefix = text[:splits[0].start()].strip()
            if prefix and len(prefix) >= min_chunk_size:
                sections.insert(0, prefix)
    else:
        # No section markers found, treat whole text as one section
        sections = [text]

    # Now chunk each section (split large sections, merge small ones)
    chunks = []
    for section in sections:
        if len(section) <= chunk_size:
            if len(section) >= min_chunk_size and is_meaningful_text(section):
                chunks.append(section)
        else:
            # Section too large, split by paragraphs
            sub_chunks = _chunk_by_paragraphs(section, chunk_size, overlap, min_chunk_size)
            chunks.extend(sub_chunks)

    return chunks


def _chunk_by_paragraphs(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    min_chunk_size: int = MIN_CHUNK_SIZE,
) -> list[str]:
    """Split text into chunks at paragraph boundaries, with overlap."""
    paragraphs = re.split(r'\n\s*\n|\n', text)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]

    chunks = []
    current_chunk = []
    current_len = 0

    for para in paragraphs:
        if current_len + len(para) > chunk_size and current_chunk:
            chunk_text = "\n".join(current_chunk)
            if len(chunk_text) >= min_chunk_size and is_meaningful_text(chunk_text):
                chunks.append(chunk_text)

            # Keep overlap: find paragraphs from end that fit in overlap size
            overlap_parts = []
            overlap_len = 0
            for p in reversed(current_chunk):
                if overlap_len + len(p) > overlap:
                    break
                overlap_parts.insert(0, p)
                overlap_len += len(p)

            current_chunk = overlap_parts
            current_len = overlap_len

        current_chunk.append(para)
        current_len += len(para)

    # Last chunk
    if current_chunk:
        chunk_text = "\n".join(current_chunk)
        if len(chunk_text) >= min_chunk_size and is_meaningful_text(chunk_text):
            chunks.append(chunk_text)

    # Fallback: if no chunks produced, use simple character splitting
    if not chunks and len(text) >= min_chunk_size:
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            if is_meaningful_text(chunk):
                chunks.append(chunk)
            start += chunk_size - overlap

    return chunks



def get_embedding(text: str) -> list[float]:
    """Get embedding vector for a text string."""
    response = client.embeddings.create(input=text, model=EMBEDDING_MODEL)
    return response.data[0].embedding


def get_embeddings_batch(texts: list[str], batch_size: int = 100) -> list[list[float]]:
    """Get embeddings for multiple texts in batches."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(input=batch, model=EMBEDDING_MODEL)
        all_embeddings.extend([d.embedding for d in response.data])
        print(f"  Embedded batch {i // batch_size + 1}/{(len(texts) - 1) // batch_size + 1}")
    return all_embeddings


def ingest():
    """Main ingestion pipeline."""
    # Step 1: Unzip
    print("=== Step 1: Unzipping PDFs ===")
    unzip_pdfs()

    # Find all PDFs (recursively)
    pdf_files = []
    for root, _dirs, files in os.walk(PDF_DIR):
        for f in files:
            if f.lower().endswith(".pdf"):
                pdf_files.append(os.path.join(root, f))

    if not pdf_files:
        print("No PDF files found!")
        return

    print(f"Found {len(pdf_files)} PDF files")

    # Step 2: Extract text and chunk (section-aware)
    print("\n=== Step 2: Extracting text and chunking (section-aware) ===")
    all_chunks = []
    all_metadatas = []
    all_ids = []

    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        regulation_name = os.path.splitext(filename)[0]
        print(f"Processing: {filename}")

        pages = extract_text_from_pdf(pdf_path)
        if not pages:
            print(f"  No text extracted from {filename}, skipping")
            continue

        for page_data in pages:
            chunks = chunk_text_section_aware(page_data["text"])
            for chunk_idx, chunk in enumerate(chunks):
                source_name = regulation_name

                # Prepend source header to chunk for better embedding context
                chunk_with_header = f"[{source_name}]\n{chunk}"

                chunk_id = hashlib.md5(
                    f"{filename}_{page_data['page']}_{chunk_idx}".encode()
                ).hexdigest()

                all_chunks.append(chunk_with_header)
                all_metadatas.append({
                    "source": source_name,
                    "filename": filename,
                    "page": page_data["page"],
                    "chunk_index": chunk_idx,
                })
                all_ids.append(chunk_id)

    print(f"Total chunks: {len(all_chunks)}")

    if not all_chunks:
        print("No chunks to ingest!")
        return

    # Step 3: Create embeddings
    print("\n=== Step 3: Creating embeddings ===")
    embeddings = get_embeddings_batch(all_chunks)

    # Step 4: Store in ChromaDB
    print("\n=== Step 4: Storing in ChromaDB ===")
    os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

    # Delete existing collection if exists
    try:
        chroma_client.delete_collection(CHROMA_COLLECTION)
    except Exception:
        pass

    collection = chroma_client.get_or_create_collection(
        name=CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    # Add in batches (ChromaDB limit)
    batch_size = 500
    for i in range(0, len(all_chunks), batch_size):
        end = min(i + batch_size, len(all_chunks))
        collection.add(
            ids=all_ids[i:end],
            embeddings=embeddings[i:end],
            documents=all_chunks[i:end],
            metadatas=all_metadatas[i:end],
        )
        print(f"  Added batch {i // batch_size + 1}/{(len(all_chunks) - 1) // batch_size + 1}")

    print(f"\nDone! Collection '{CHROMA_COLLECTION}' has {collection.count()} documents.")


if __name__ == "__main__":
    ingest()
