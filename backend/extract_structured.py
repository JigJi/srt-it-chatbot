"""
One-time structured data extraction from PDFs using GPT-4o.
Reads each PDF → sends text to GPT-4o → saves structured JSON per document.
Resume-safe: skips files that already have a JSON output.

Usage:
    cd backend && python extract_structured.py
"""

import os
import re
import sys
import json
import time
import hashlib

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from pypdf import PdfReader
from openai import OpenAI

from config import OPENAI_API_KEY, PDF_DIR, STRUCTURED_DATA_DIR

client = OpenAI(api_key=OPENAI_API_KEY)

# GPT-4o for higher quality Thai analysis (one-time cost)
EXTRACTION_MODEL = "gpt-4o"
MAX_CHARS_PER_REQUEST = 25_000  # Thai text ~0.7 tok/char; keep under 30K TPM limit
PAGE_OVERLAP = 2  # overlap pages when splitting large docs


EXTRACTION_PROMPT = """คุณคือผู้เชี่ยวชาญด้านการวิเคราะห์เอกสารระเบียบข้อบังคับของการรถไฟแห่งประเทศไทย (รฟท.)

วิเคราะห์เอกสารต่อไปนี้และสร้าง JSON ตามโครงสร้างที่กำหนด

กฎสำคัญ:
1. แก้ไขปัญหาสระอำแตก: แทนที่ "อ า" → "อำ", "ค า" → "คำ", "น า" → "นำ", "จ า" → "จำ", "ท า" → "ทำ" ฯลฯ ทุกที่ที่พบ (เกิดจาก PDF extraction error)
2. แปลงเลขไทย (๐-๙) เป็นเลขอารบิก (0-9)
3. แบ่ง sections ตามโครงสร้างจริงของเอกสาร (ข้อ, มาตรา, หมวด)
4. ถ้า section ข้ามหลายหน้า ให้รวมเนื้อหาทั้งหมดเข้าด้วยกัน
5. สร้าง Q&A pairs ที่เป็นคำถามที่พนักงาน รฟท. จะถามจริงๆ ในชีวิตการทำงาน

JSON Schema:
{
  "regulation_number": "เลขฉบับ เช่น 1.8 (ถ้ามี, ไม่มีใส่ null)",
  "regulation_type": "ระเบียบ|ข้อบังคับ|คำสั่ง|ประกาศ|อื่นๆ",
  "title": "ชื่อเต็มของระเบียบ/ข้อบังคับ",
  "effective_date": "YYYY-MM-DD (ถ้าหาได้, ไม่มีใส่ null)",
  "summary": "สรุปสาระสำคัญ 1-3 ประโยค",
  "topics": ["หัวข้อหลักที่เกี่ยวข้อง"],
  "sections": [
    {
      "section_id": "เลขฉบับ_s1 (เช่น 1.8_s1)",
      "section_number": "ข้อ 1 (ตามที่ปรากฏในเอกสาร)",
      "section_title": "หัวข้อของข้อนั้น (ถ้ามี)",
      "section_type": "definition|provision|procedure|penalty|condition|general",
      "content_cleaned": "เนื้อหาเต็มที่แก้สระอำและเลขไทยแล้ว",
      "page_start": 1,
      "page_end": 1,
      "key_facts": ["ข้อเท็จจริงสำคัญ สั้นกระชับ"],
      "amounts": [{"description": "คำอธิบาย", "value": 10, "unit": "วัน"}]
    }
  ],
  "qa_pairs": [
    {
      "question": "คำถามที่พนักงานจะถามจริงๆ",
      "answer": "คำตอบกระชับ อ้างอิงจากเนื้อหา",
      "section_ref": "ข้อ 5",
      "question_type": "factual_number|procedure|definition|condition"
    }
  ],
  "cross_references": [
    {"target_regulation": "1.6", "context": "บริบทที่อ้างถึง"}
  ]
}

หมายเหตุ:
- ถ้าเอกสารไม่มีเลขข้อ ให้แบ่งตามย่อหน้าหรือหัวข้อที่เป็นธรรมชาติ
- amounts ให้สกัดตัวเลขที่สำคัญ เช่น จำนวนวัน, จำนวนเงิน, อัตรา, เปอร์เซ็นต์
- qa_pairs ควรครอบคลุมประเด็นสำคัญทุกข้อ สร้างอย่างน้อย 3 คำถามต่อเอกสาร
- key_facts ต่อ section ควรสั้นกระชับ ไม่เกิน 2-3 ข้อ"""


def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    """Extract text from PDF, returns list of {page, text}."""
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            pages.append({"page": i + 1, "text": text.strip()})
    return pages


def pages_to_text(pages: list[dict]) -> str:
    """Combine page dicts into single text with page markers."""
    parts = []
    for p in pages:
        parts.append(f"--- หน้า {p['page']} ---\n{p['text']}")
    return "\n\n".join(parts)


def split_pages_for_api(pages: list[dict], max_chars: int = MAX_CHARS_PER_REQUEST) -> list[list[dict]]:
    """Split pages into chunks that fit within API char limit, with overlap."""
    if not pages:
        return []

    full_text = pages_to_text(pages)
    if len(full_text) <= max_chars:
        return [pages]

    chunks = []
    current_chunk = []
    current_len = 0

    for p in pages:
        page_text = f"--- หน้า {p['page']} ---\n{p['text']}\n\n"
        page_len = len(page_text)

        if current_len + page_len > max_chars and current_chunk:
            chunks.append(current_chunk)
            # Overlap: keep last PAGE_OVERLAP pages
            overlap_pages = current_chunk[-PAGE_OVERLAP:] if len(current_chunk) >= PAGE_OVERLAP else current_chunk[:]
            current_chunk = list(overlap_pages)
            current_len = sum(len(f"--- หน้า {pp['page']} ---\n{pp['text']}\n\n") for pp in current_chunk)

        current_chunk.append(p)
        current_len += page_len

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def call_gpt4o_extract(text: str, filename: str, part_info: str = "", max_retries: int = 3) -> dict:
    """Send text to GPT-4o for structured extraction with retry on rate limit."""
    user_content = f"ชื่อไฟล์: {filename}\n{part_info}\n\nเนื้อหาเอกสาร:\n{text}"

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=EXTRACTION_MODEL,
                messages=[
                    {"role": "system", "content": EXTRACTION_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                response_format={"type": "json_object"},
                temperature=0,
                max_tokens=16000,
            )
            result = json.loads(response.choices[0].message.content)
            return result
        except Exception as e:
            if "429" in str(e) or "rate_limit" in str(e):
                wait = 30 * (attempt + 1)
                print(f"    Rate limited, waiting {wait}s (attempt {attempt+1}/{max_retries})...")
                time.sleep(wait)
            else:
                raise
    raise Exception(f"Failed after {max_retries} retries for {filename}")


def merge_extracted_parts(parts: list[dict]) -> dict:
    """Merge multiple extraction results from split document into one."""
    if len(parts) == 1:
        return parts[0]

    base = parts[0].copy()

    # Merge sections — deduplicate by section_number
    all_sections = []
    seen_section_numbers = set()
    for part in parts:
        for section in part.get("sections", []):
            sec_num = section.get("section_number", "")
            if sec_num and sec_num in seen_section_numbers:
                # Update existing section if this part has more content
                for existing in all_sections:
                    if existing.get("section_number") == sec_num:
                        if len(section.get("content_cleaned", "")) > len(existing.get("content_cleaned", "")):
                            existing.update(section)
                        break
            else:
                seen_section_numbers.add(sec_num)
                all_sections.append(section)
    base["sections"] = all_sections

    # Merge Q&A pairs — deduplicate by question text
    all_qa = []
    seen_questions = set()
    for part in parts:
        for qa in part.get("qa_pairs", []):
            q = qa.get("question", "")
            if q not in seen_questions:
                seen_questions.add(q)
                all_qa.append(qa)
    base["qa_pairs"] = all_qa

    # Merge cross_references — deduplicate by target
    all_refs = []
    seen_refs = set()
    for part in parts:
        for ref in part.get("cross_references", []):
            target = ref.get("target_regulation", "")
            if target not in seen_refs:
                seen_refs.add(target)
                all_refs.append(ref)
    base["cross_references"] = all_refs

    # Merge topics
    all_topics = []
    for part in parts:
        for t in part.get("topics", []):
            if t not in all_topics:
                all_topics.append(t)
    base["topics"] = all_topics

    return base


def get_output_path(filename: str) -> str:
    """Get JSON output path for a PDF filename."""
    name = os.path.splitext(filename)[0]
    return os.path.join(STRUCTURED_DATA_DIR, f"{name}.json")


def process_single_pdf(pdf_path: str) -> dict | None:
    """Process one PDF file → structured JSON."""
    filename = os.path.basename(pdf_path)

    pages = extract_text_from_pdf(pdf_path)
    if not pages:
        print(f"  [SKIP] No text in {filename}")
        return None

    total_chars = sum(len(p["text"]) for p in pages)
    print(f"  {filename}: {len(pages)} pages, {total_chars:,} chars")

    page_chunks = split_pages_for_api(pages)

    if len(page_chunks) == 1:
        # Single request
        text = pages_to_text(page_chunks[0])
        result = call_gpt4o_extract(text, filename)
    else:
        # Multiple requests for large docs
        print(f"  Large doc — splitting into {len(page_chunks)} parts")
        parts = []
        for i, chunk in enumerate(page_chunks):
            text = pages_to_text(chunk)
            page_range = f"หน้า {chunk[0]['page']}-{chunk[-1]['page']}"
            part_info = f"ส่วนที่ {i+1}/{len(page_chunks)} ({page_range})"
            print(f"    Extracting part {i+1}/{len(page_chunks)} ({page_range})...")
            part_result = call_gpt4o_extract(text, filename, part_info)
            parts.append(part_result)
            if i < len(page_chunks) - 1:
                time.sleep(1)  # Rate limit courtesy

        result = merge_extracted_parts(parts)

    return result


def fix_section_ids(result: dict) -> dict:
    """Ensure section_ids are consistent with regulation_number."""
    reg_num = result.get("regulation_number") or "unknown"
    for i, section in enumerate(result.get("sections", []), 1):
        if not section.get("section_id") or section["section_id"].startswith("unknown"):
            section["section_id"] = f"{reg_num}_s{i}"
    return result


def main():
    os.makedirs(STRUCTURED_DATA_DIR, exist_ok=True)

    # Find all PDFs
    pdf_files = []
    for root, _dirs, files in os.walk(PDF_DIR):
        for f in files:
            if f.lower().endswith(".pdf"):
                pdf_files.append(os.path.join(root, f))

    if not pdf_files:
        print("No PDF files found!")
        return

    print(f"Found {len(pdf_files)} PDF files")

    # Process each PDF
    processed = 0
    skipped_existing = 0
    skipped_empty = 0
    errors = 0

    for i, pdf_path in enumerate(sorted(pdf_files), 1):
        filename = os.path.basename(pdf_path)
        output_path = get_output_path(filename)

        # Resume support: skip if JSON already exists
        if os.path.exists(output_path):
            skipped_existing += 1
            print(f"[{i}/{len(pdf_files)}] SKIP (exists): {filename}")
            continue

        print(f"[{i}/{len(pdf_files)}] Processing: {filename}")

        try:
            result = process_single_pdf(pdf_path)

            if result is None:
                skipped_empty += 1
                continue

            result = fix_section_ids(result)

            # Save JSON
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

            n_sections = len(result.get("sections", []))
            n_qa = len(result.get("qa_pairs", []))
            print(f"  -> Saved: {n_sections} sections, {n_qa} Q&A pairs")
            processed += 1

        except Exception as e:
            print(f"  [ERROR] {filename}: {e}")
            errors += 1

        # Rate limit between files (TPM limit requires spacing)
        if i < len(pdf_files):
            time.sleep(5)

    print(f"\n=== Summary ===")
    print(f"Processed: {processed}")
    print(f"Skipped (existing): {skipped_existing}")
    print(f"Skipped (empty/scan): {skipped_empty}")
    print(f"Errors: {errors}")
    print(f"Output dir: {STRUCTURED_DATA_DIR}")


if __name__ == "__main__":
    main()
