"""
MCP Server for SRT Chatbot — exposes RAG tools via stdio transport.
Allows Claude Code to query SRT regulations directly.
"""

import sys
import os
import json

# Ensure backend directory is in path for imports
sys.path.insert(0, os.path.dirname(__file__))

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("srt-chatbot")


@mcp.tool()
def ask_regulation(question: str) -> str:
    """ถามคำถามเกี่ยวกับระเบียบข้อบังคับการรถไฟแห่งประเทศไทย (รฟท.)
    ระบบจะค้นหาเอกสารที่เกี่ยวข้องและสร้างคำตอบโดย GPT-4o-mini พร้อมแหล่งอ้างอิง

    Args:
        question: คำถามเกี่ยวกับระเบียบ รฟท. เป็นภาษาไทย
    """
    from rag import ask

    result = ask(question)
    reply = result["reply"]
    sources = result["sources"]

    # Format sources
    if sources:
        source_lines = []
        for s in sources:
            pages_str = ", ".join(str(p) for p in s["pages"]) if s["pages"] else "-"
            source_lines.append(f"  - {s['source']} (หน้า {pages_str})")
        reply += "\n\nแหล่งอ้างอิง:\n" + "\n".join(source_lines)

    return reply


@mcp.tool()
def search_regulation(query: str, top_k: int = 10) -> str:
    """ค้นหาเอกสารระเบียบ รฟท. ที่เกี่ยวข้องกับคำค้น (hybrid search: semantic + BM25)
    คืนเฉพาะ chunks ที่เกี่ยวข้อง ไม่ผ่าน LLM

    Args:
        query: คำค้นหาเกี่ยวกับระเบียบ รฟท.
        top_k: จำนวน chunks สูงสุดที่จะคืน (default: 10)
    """
    from rag import retrieve_context

    contexts = retrieve_context(query, top_k=top_k)

    results = []
    for i, c in enumerate(contexts, 1):
        source = c["source"]
        page = c["page"]
        page_end = c.get("page_end", 0)
        chunk_type = c.get("metadata", {}).get("chunk_type", "section")

        page_info = f"หน้า {page}"
        if page_end and page_end != page:
            page_info = f"หน้า {page}-{page_end}"

        text_preview = c["text"][:500]
        if len(c["text"]) > 500:
            text_preview += "..."

        results.append(
            f"[{i}] {source} ({page_info}) [{chunk_type}]\n{text_preview}"
        )

    if not results:
        return "ไม่พบเอกสารที่เกี่ยวข้อง"

    return f"พบ {len(results)} chunks:\n\n" + "\n\n---\n\n".join(results)


if __name__ == "__main__":
    mcp.run(transport="stdio")
