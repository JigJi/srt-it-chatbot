"""
RAG logic: query ChromaDB → build prompt → call GPT-4o-mini
Hybrid search: embedding (semantic) + BM25 (keyword) with RRF fusion
"""

import re
import json
import chromadb
from openai import OpenAI
from rank_bm25 import BM25Okapi

from config import (
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    CHAT_MODEL,
    TOP_K,
    MAX_ANSWER_TOKENS,
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION,
)

client = OpenAI(api_key=OPENAI_API_KEY)

# BM25 cache (lazy loaded, invalidated on re-ingest)
_bm25_cache = {
    "index": None,
    "docs": None,
    "ids": None,
    "metadatas": None,
}


def get_chroma_collection():
    """Get ChromaDB collection (fresh client each time to avoid stale index)."""
    chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    return chroma_client.get_or_create_collection(
        name=CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def get_query_embedding(query: str) -> list[float]:
    """Create embedding for user query."""
    response = client.embeddings.create(input=query, model=EMBEDDING_MODEL)
    return response.data[0].embedding


_THAI_TO_ARABIC = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_ARABIC_TO_THAI = str.maketrans("0123456789", "๐๑๒๓๔๕๖๗๘๙")


def normalize_numerals(text: str) -> str:
    """Normalize Thai numerals to Arabic numerals for consistent matching."""
    return text.translate(_THAI_TO_ARABIC)


def thai_tokenize(text: str) -> list[str]:
    """Thai tokenizer with numeral normalization for BM25 matching."""
    # Normalize Thai numerals to Arabic before tokenizing
    normalized = normalize_numerals(text.lower())
    tokens = re.findall(r'[\u0E00-\u0E7F]+|[a-zA-Z0-9.]+', normalized)
    return [t for t in tokens if len(t) > 1]


def extract_regulation_ref(query: str) -> str | None:
    """Extract regulation number reference from query (e.g. '2.1', '๓.๕', '1.12')."""
    normalized = normalize_numerals(query)
    # Match "ฉบับที่ X.Y" pattern
    match = re.search(r'(?:ฉบับที่|ฉบับ)\s*([0-9]+(?:\.[0-9]+)?)', normalized)
    if match:
        return match.group(1)
    # Also match "ข้อ X.Y" at start of query context
    match = re.search(r'(?:ข้อบังคับ|ระเบียบ).*?([0-9]+\.[0-9]+)', normalized)
    if match:
        return match.group(1)
    return None


def get_bm25_index():
    """Build BM25 index from all ChromaDB documents (lazy load + cache)."""
    if _bm25_cache["index"] is not None:
        return _bm25_cache["index"], _bm25_cache["docs"], _bm25_cache["ids"], _bm25_cache["metadatas"]

    collection = get_chroma_collection()
    all_data = collection.get(include=["documents", "metadatas"])

    docs = all_data["documents"]
    ids = all_data["ids"]
    metadatas = all_data["metadatas"]

    tokenized_docs = [thai_tokenize(doc) for doc in docs]
    bm25 = BM25Okapi(tokenized_docs)

    _bm25_cache["index"] = bm25
    _bm25_cache["docs"] = docs
    _bm25_cache["ids"] = ids
    _bm25_cache["metadatas"] = metadatas

    return bm25, docs, ids, metadatas


def bm25_search(query: str, top_k: int) -> list[dict]:
    """Keyword search using BM25."""
    bm25, docs, ids, metadatas = get_bm25_index()
    tokenized_query = thai_tokenize(query)
    if not tokenized_query:
        return []

    scores = bm25.get_scores(tokenized_query)

    # Get top_k indices by score
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    results = []
    for idx in top_indices:
        if scores[idx] > 0:
            results.append({
                "id": ids[idx],
                "text": docs[idx],
                "source": metadatas[idx].get("source", ""),
                "page": metadatas[idx].get("page", 0),
                "score": float(scores[idx]),
            })
    return results


def invalidate_bm25_cache():
    """Clear BM25 cache (call after re-ingest)."""
    _bm25_cache["index"] = None
    _bm25_cache["docs"] = None
    _bm25_cache["ids"] = None
    _bm25_cache["metadatas"] = None


def rewrite_query(query: str) -> str:
    """Rewrite conversational query into focused search terms."""
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "แปลงคำถามของผู้ใช้เป็นประโยคค้นหาสำหรับค้นระเบียบราชการ\n"
                    "กฎ:\n"
                    "1. คงคำสำคัญทุกคำไว้ ไม่ต้องย่อจนสั้นเกินไป\n"
                    "2. ห้ามลบเลขฉบับระเบียบ วันที่ ตัวเลข หรือรหัสใดๆ ออก\n"
                    "3. ขยายคำย่อ เช่น รฟท. → การรถไฟแห่งประเทศไทย, พรบ. → พระราชบัญญัติ\n"
                    "4. ตอบเฉพาะประโยคค้นหา"
                ),
            },
            {"role": "user", "content": query},
        ],
        temperature=0,
        max_tokens=100,
    )
    return response.choices[0].message.content.strip()


def retrieve_context(query: str, top_k: int = TOP_K) -> list[dict]:
    """Hybrid retrieval: embedding + BM25 with Reciprocal Rank Fusion."""
    collection = get_chroma_collection()

    # Rewrite query for semantic search
    search_query = rewrite_query(query)

    # Detect specific regulation reference for source boosting
    reg_ref = extract_regulation_ref(query)

    # --- Embedding search (uses rewritten query) ---
    query_embedding = get_query_embedding(search_query)
    emb_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    # --- BM25 search (both original + rewritten query for coverage) ---
    bm25_results_orig = bm25_search(query, top_k)
    bm25_results_rewritten = bm25_search(search_query, top_k)
    # Merge: deduplicate, keep best score
    bm25_seen = {}
    for r in bm25_results_orig + bm25_results_rewritten:
        if r["id"] not in bm25_seen or r["score"] > bm25_seen[r["id"]]["score"]:
            bm25_seen[r["id"]] = r
    bm25_results = sorted(bm25_seen.values(), key=lambda x: x["score"], reverse=True)[:top_k]

    # --- Reciprocal Rank Fusion (RRF) ---
    rrf_k = 60  # standard RRF constant
    doc_scores = {}  # id -> {score, text, source, page}

    # Score embedding results
    for i in range(len(emb_results["ids"][0])):
        doc_id = emb_results["ids"][0][i]
        rank = i + 1
        rrf_score = 1.0 / (rrf_k + rank)
        doc_scores[doc_id] = {
            "text": emb_results["documents"][0][i],
            "source": emb_results["metadatas"][0][i].get("source", ""),
            "page": emb_results["metadatas"][0][i].get("page", 0),
            "distance": emb_results["distances"][0][i],
            "rrf_score": rrf_score,
        }

    # Score BM25 results and merge
    for rank, result in enumerate(bm25_results, 1):
        doc_id = result["id"]
        rrf_score = 1.0 / (rrf_k + rank)
        if doc_id in doc_scores:
            doc_scores[doc_id]["rrf_score"] += rrf_score
        else:
            doc_scores[doc_id] = {
                "text": result["text"],
                "source": result["source"],
                "page": result["page"],
                "distance": 1.0,  # default for BM25-only results
                "rrf_score": rrf_score,
            }

    # --- Source boosting: if query references a specific regulation number ---
    if reg_ref:
        for doc_id, doc in doc_scores.items():
            source_normalized = normalize_numerals(doc["source"])
            if reg_ref in source_normalized:
                doc["rrf_score"] *= 5.0  # strong boost for matching regulation

    # Sort by RRF score and take top_k
    sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1]["rrf_score"], reverse=True)[:top_k]

    contexts = []
    seen_ids = set()
    for doc_id, doc in sorted_docs:
        seen_ids.add(doc_id)
        contexts.append({
            "text": doc["text"],
            "source": doc["source"],
            "page": doc["page"],
            "distance": doc["distance"],
            "primary": True,
        })

    # --- Adjacent page expansion for top 3 sources (±2 pages) ---
    source_best = {}
    for c in contexts:
        src = c["source"]
        dist = c["distance"]
        if src not in source_best or dist < source_best[src]:
            source_best[src] = dist

    top_sources = [s for s, _ in sorted(source_best.items(), key=lambda x: x[1])[:3]]

    for source in top_sources:
        pages_found = {c["page"] for c in contexts if c["source"] == source}
        needed = set()
        for p in pages_found:
            for offset in [-2, -1, 1, 2]:
                adj = p + offset
                if adj > 0:
                    needed.add(adj)
        needed -= pages_found

        for page in needed:
            try:
                extra = collection.get(
                    where={"$and": [{"source": source}, {"page": page}]},
                    include=["documents", "metadatas"],
                )
                for j, eid in enumerate(extra["ids"]):
                    if eid not in seen_ids:
                        seen_ids.add(eid)
                        contexts.append({
                            "text": extra["documents"][j],
                            "source": extra["metadatas"][j].get("source", ""),
                            "page": extra["metadatas"][j].get("page", 0),
                            "distance": source_best.get(source, 1.0),
                            "primary": False,
                        })
            except Exception:
                pass

    return contexts


SYSTEM_PROMPT = """คุณคือเจ้าหน้าที่ผู้เชี่ยวชาญด้านระเบียบข้อบังคับของการรถไฟแห่งประเทศไทย (รฟท./SRT)
ตอบคำถามโดยอ้างอิงจากเอกสารที่ให้มาเท่านั้น

กฎ:
1. ตอบเป็นภาษาไทย ใช้ภาษาราชการ สุภาพ ใช้สรรพนาม "ผม" เรียกผู้ถามว่า "ท่าน" ลงท้ายด้วย "ครับ"
2. ตอบกระชับ ตรงประเด็น ไม่พูดซ้ำ ไม่สรุปท้ายคำตอบ แต่ต้องครบถ้วน — ถ้าคำถามถามขั้นตอนหรือรายละเอียดหลายข้อ ให้ตอบครบทุกข้อ
3. เมื่อตอบจำนวน: คำนวณให้เสร็จก่อนตอบ ห้ามตอบตัวเลขดิบที่ยังไม่ได้คำนวณ เช่น ถ้าระเบียบระบุ 13 วัน/ปี สะสมได้ 3 ปี ต้องตอบ "39 วัน (13 วัน/ปี × 3 ปี)" ห้ามตอบ "13 วัน"
4. อ้างอิงเฉพาะระเบียบที่ใช้ตอบจริง ถ้ามีเอกสารหลายฉบับที่เกี่ยวข้อง ให้อ้างอิงทุกฉบับ
5. พยายามตอบคำถามให้ได้มากที่สุดจากเอกสารที่ให้มา — แม้เอกสารไม่ได้ระบุตรงๆ แต่สามารถอนุมานได้ตามหลักเหตุผลจากเนื้อหาที่มี ให้ตอบโดยอ้างอิงส่วนที่เกี่ยวข้อง ตอบว่า "ไม่พบ" เฉพาะเมื่อเอกสารไม่ได้กล่าวถึงเรื่องนั้นเลย
6. เมื่อตอบวันที่ ตัวเลข จำนวนเงิน จำนวนวัน: ค้นหาข้อมูลจากเอกสารก่อน แล้วคัดลอกค่าที่พบโดยตรง ห้ามใช้ข้อมูลจากความจำ ถ้าเอกสารระบุเป็นเลขไทย (เช่น ๑ กุมภาพันธ์ ๒๕๔๕) ให้แปลงเป็นเลขอารบิกได้ แต่ห้ามเปลี่ยนค่า
7. ถ้าคำถามถามถึงระเบียบ "ฉบับที่ X.Y" ให้ตอบจากเอกสารที่ตรงกับฉบับนั้น ห้ามใช้เอกสารจากฉบับอื่นมาตอบแทน
8. ท้ายคำตอบ ให้ระบุชื่อเอกสารที่ใช้ตอบจริงในรูปแบบนี้เท่านั้น (คัดลอกชื่อจาก [แหล่งอ้างอิง: ...] ที่ใช้จริง):
<<REFS>>ชื่อเอกสาร 1||ชื่อเอกสาร 2<</REFS>>
ถ้าใช้เอกสารเดียวก็ใส่ชื่อเดียว ห้ามใส่ชื่อเอกสารที่ไม่ได้ใช้ตอบ"""


def build_prompt(query: str, contexts: list[dict]) -> list[dict]:
    """Build chat messages with system prompt, context, and user query."""
    context_text = "\n\n".join(
        f"[แหล่งอ้างอิง: {c['source']}, หน้า {c['page']}]\n{c['text']}"
        for c in contexts
    )

    user_message = f"""เอกสารอ้างอิง:
{context_text}

คำถาม: {query}"""

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]


def ask(query: str) -> dict:
    """Full RAG pipeline: retrieve → prompt → generate answer."""
    contexts = retrieve_context(query)

    messages = build_prompt(query, contexts)

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=0,
        max_tokens=MAX_ANSWER_TOKENS,
    )

    answer = response.choices[0].message.content
    # Convert any Thai numerals in the answer to Arabic
    answer = answer.translate(_THAI_TO_ARABIC)

    # --- Parse <<REFS>> tag from LLM answer ---
    refs_match = re.search(r'<<REFS>>(.+?)<</REFS>>', answer, re.DOTALL)
    cited_names = None
    if refs_match:
        raw_refs = refs_match.group(1).strip()
        cited_names = [name.strip() for name in raw_refs.split("||") if name.strip()]
        answer = answer[:refs_match.start()].rstrip()

    sources = _build_sources(contexts, cited_names)

    return {
        "reply": answer,
        "sources": sources,
    }


def _build_sources(contexts: list[dict], cited_names: list[str] | None) -> list[dict]:
    """Build filtered source list from contexts and cited names."""
    source_pages = {}
    source_order = []
    for c in contexts:
        if not c.get("primary", False):
            continue
        src = c["source"]
        if src not in source_pages:
            source_pages[src] = set()
            source_order.append(src)
        source_pages[src].add(c["page"])

    thai_to_arabic = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")

    if cited_names:
        filtered_order = []
        for src in source_order:
            src_normalized = normalize_numerals(src)
            for cited in cited_names:
                cited_normalized = normalize_numerals(cited)
                if (cited_normalized in src_normalized
                        or src_normalized in cited_normalized
                        or _match_regulation_number(src_normalized, cited_normalized)):
                    filtered_order.append(src)
                    break
        return [
            {"source": src.translate(thai_to_arabic), "pages": sorted(source_pages[src])}
            for src in filtered_order
        ]
    else:
        return [
            {"source": src.translate(thai_to_arabic), "pages": sorted(source_pages[src])}
            for src in source_order[:3]
        ]


def ask_stream(query: str):
    """Streaming RAG pipeline: retrieve → prompt → stream tokens as SSE events.

    Yields SSE-formatted strings:
      data: {"type":"token","content":"..."}\n\n
      data: {"type":"done","sources":[...]}\n\n
    """
    contexts = retrieve_context(query)
    messages = build_prompt(query, contexts)

    stream = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=0,
        max_tokens=MAX_ANSWER_TOKENS,
        stream=True,
    )

    full_answer = []
    ref_buffer = ""       # buffer when we suspect <<REFS>> tag is starting
    in_ref_zone = False   # True once we've confirmed we're inside <<REFS>>
    pending_ws = ""       # buffer trailing whitespace (might precede <<REFS>>)

    def _make_event(text):
        return f"data: {json.dumps({'type': 'token', 'content': text}, ensure_ascii=False)}\n\n"

    for chunk in stream:
        delta = chunk.choices[0].delta
        if not delta.content:
            continue

        token = delta.content.translate(_THAI_TO_ARABIC)

        if in_ref_zone:
            ref_buffer += token
            continue

        # Buffer pure-whitespace tokens (might be \n\n before <<REFS>>)
        if not token.strip():
            pending_ws += token
            continue

        # Non-whitespace arrived — prepend any pending whitespace
        token = pending_ws + token
        pending_ws = ""

        # Check if we might be entering a <<REFS>> tag
        ref_buffer += token
        if "<<" in ref_buffer:
            if "<<REFS>>" in ref_buffer:
                # Confirmed: send everything before <<REFS>> (strip trailing ws)
                before_refs = ref_buffer.split("<<REFS>>")[0].rstrip()
                if before_refs:
                    full_answer.append(before_refs)
                    yield _make_event(before_refs)
                ref_buffer = ref_buffer.split("<<REFS>>", 1)[1]
                in_ref_zone = True
                continue
            # Still ambiguous — check if it's clearly NOT going to be <<REFS>>
            partial = ref_buffer[ref_buffer.index("<<"):]
            expected_prefix = "<<REFS>>"[:len(partial)]
            if partial != expected_prefix:
                # Not a refs tag — flush the whole buffer
                full_answer.append(ref_buffer)
                yield _make_event(ref_buffer)
                ref_buffer = ""
            # else: keep buffering, it could still become <<REFS>>
        elif ref_buffer.endswith("<"):
            # Single < at end — might be start of << in next token, hold it back
            flush = ref_buffer[:-1]
            if flush:
                full_answer.append(flush)
                yield _make_event(flush)
            ref_buffer = "<"
        else:
            # No << risk — safe to flush
            full_answer.append(ref_buffer)
            yield _make_event(ref_buffer)
            ref_buffer = ""

    # Stream ended — flush remaining non-ref buffer (strip trailing whitespace)
    remaining = pending_ws + ref_buffer if not in_ref_zone else ""
    remaining = remaining.rstrip()
    if remaining:
        full_answer.append(remaining)
        yield _make_event(remaining)

    # Parse <<REFS>> from buffered content (if we were in ref zone)
    full_text = "".join(full_answer)
    cited_names = None
    if in_ref_zone:
        refs_match = re.search(r'^(.+?)<</REFS>>', ref_buffer, re.DOTALL)
        if refs_match:
            raw_refs = refs_match.group(1).strip()
            cited_names = [name.strip() for name in raw_refs.split("||") if name.strip()]
    else:
        # Fallback: check full answer in case <<REFS>> wasn't detected during streaming
        refs_match = re.search(r'<<REFS>>(.+?)<</REFS>>', full_text, re.DOTALL)
        if refs_match:
            raw_refs = refs_match.group(1).strip()
            cited_names = [name.strip() for name in raw_refs.split("||") if name.strip()]

    sources = _build_sources(contexts, cited_names)
    yield f"data: {json.dumps({'type': 'done', 'sources': sources}, ensure_ascii=False)}\n\n"


def _match_regulation_number(a: str, b: str) -> bool:
    """Check if two source names share a regulation number like '2.1' or '3.5'."""
    nums_a = set(re.findall(r'[0-9]+\.[0-9]+', a))
    nums_b = set(re.findall(r'[0-9]+\.[0-9]+', b))
    return bool(nums_a & nums_b)
