"""
QA Audit Script for SRT Chatbot
- Generate 100 questions from regulation content
- Send to bot API
- Evaluate answers using GPT
- Write report
"""

import os
import sys
import json
import time
import requests
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from openai import OpenAI
from config import OPENAI_API_KEY, CHAT_MODEL, CHROMA_PERSIST_DIR, CHROMA_COLLECTION
import chromadb

client = OpenAI(api_key=OPENAI_API_KEY)
API_BASE = "http://localhost:8001"
API_URL = f"{API_BASE}/api/chat"

# Auth token (lazy-loaded)
_auth_token = None


def get_auth_token() -> str:
    """Login and get JWT token for API calls."""
    global _auth_token
    if _auth_token:
        return _auth_token
    r = requests.post(f"{API_BASE}/api/login", json={"username": "testuser", "password": "testpass"}, timeout=10)
    if r.status_code == 200:
        _auth_token = r.json()["token"]
        return _auth_token
    raise Exception(f"Login failed: {r.status_code} {r.text}")


def get_regulation_samples():
    """Get sample content from each regulation for question generation."""
    chroma = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    col = chroma.get_collection(CHROMA_COLLECTION)
    r = col.get(include=["documents", "metadatas"])

    # Group by source
    by_source = {}
    for i in range(len(r["ids"])):
        src = r["metadatas"][i].get("source", "")
        page = r["metadatas"][i].get("page", 0)
        doc = r["documents"][i]
        if src not in by_source:
            by_source[src] = []
        by_source[src].append({"page": page, "text": doc})

    # Sort each source's chunks by page
    for src in by_source:
        by_source[src].sort(key=lambda x: x["page"])

    return by_source


def generate_questions(samples: dict) -> list[dict]:
    """Generate 100 questions from regulation content using GPT."""
    # Build content summaries for GPT
    summaries = []
    for src, chunks in samples.items():
        # Take first 2 chunks from each source (enough to understand content)
        text_sample = "\n".join(c["text"][:500] for c in chunks[:2])
        summaries.append(f"[{src}]\n{text_sample}")

    # Split into batches to fit context
    batch_size = 10
    all_questions = []
    sources_list = list(samples.keys())

    # Calculate questions per batch
    total_batches = (len(sources_list) + batch_size - 1) // batch_size
    questions_per_batch = max(2, 100 // total_batches)

    for batch_idx in range(0, len(sources_list), batch_size):
        batch_sources = sources_list[batch_idx : batch_idx + batch_size]
        batch_summaries = []
        for src in batch_sources:
            chunks = samples[src]
            text_sample = "\n".join(c["text"][:500] for c in chunks[:2])
            batch_summaries.append(f"[{src}]\n{text_sample}")

        remaining = 100 - len(all_questions)
        n_questions = min(questions_per_batch + 1, remaining)
        if n_questions <= 0:
            break

        content = "\n\n---\n\n".join(batch_summaries)

        prompt = f"""จากเนื้อหาระเบียบข้อบังคับการรถไฟแห่งประเทศไทยด้านล่าง สร้างคำถาม {n_questions} ข้อที่หลากหลาย

ประเภทคำถามที่ต้องการ (กระจายให้ครบทุกประเภท):
- คำถามที่ถามตัวเลข/จำนวน (เช่น กี่วัน กี่บาท กี่ปี)
- คำถามที่ถามขั้นตอน/วิธีปฏิบัติ
- คำถามที่ถามเงื่อนไข/สิทธิ
- คำถามที่ถามความหมาย/นิยาม
- คำถามแบบสถานการณ์จำลอง (เช่น "ถ้าพนักงาน X ทำ Y จะ...")

กฎ:
1. คำถามต้องสามารถตอบได้จากเนื้อหาที่ให้
2. คำถามต้องเป็นภาษาไทย เขียนแบบที่พนักงานจะถามจริงๆ (ไม่ต้องเป็นทางการมาก)
3. ระบุคำตอบที่ถูกต้องสั้นๆ ตามเนื้อหา
4. ระบุระเบียบที่เป็นแหล่งอ้างอิง

ตอบในรูปแบบ JSON array:
[
  {{
    "question": "คำถาม",
    "expected_answer": "คำตอบที่ถูกต้องสั้นๆ",
    "source_regulation": "ชื่อระเบียบ",
    "category": "ตัวเลข|ขั้นตอน|เงื่อนไข|ความหมาย|สถานการณ์"
  }}
]

เนื้อหาระเบียบ:
{content}"""

        try:
            response = client.chat.completions.create(
                model=CHAT_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=4000,
                response_format={"type": "json_object"},
            )
            result = json.loads(response.choices[0].message.content)
            questions = result if isinstance(result, list) else result.get("questions", result.get("data", []))
            all_questions.extend(questions)
            print(f"  Batch {batch_idx // batch_size + 1}/{total_batches}: generated {len(questions)} questions (total: {len(all_questions)})")
        except Exception as e:
            print(f"  Batch error: {e}")

    return all_questions[:100]


def ask_bot(question: str) -> dict:
    """Send question to bot API and get response."""
    try:
        token = get_auth_token()
        headers = {"Authorization": f"Bearer {token}"}
        r = requests.post(API_URL, json={"message": question}, headers=headers, timeout=60)
        if r.status_code == 200:
            return r.json()
        return {"reply": f"ERROR: HTTP {r.status_code}", "sources": []}
    except Exception as e:
        return {"reply": f"ERROR: {str(e)}", "sources": []}


def evaluate_answer(question: str, expected: str, bot_reply: str, source_reg: str, bot_sources: list) -> dict:
    """Use GPT to evaluate the bot's answer."""
    sources_text = ", ".join(
        f"{s.get('source', '')} (p.{s.get('pages', s.get('page', '?'))})"
        for s in bot_sources
    )

    prompt = f"""ประเมินคำตอบของ chatbot ระเบียบการรถไฟฯ

คำถาม: {question}
คำตอบที่ถูกต้อง (จากเอกสาร): {expected}
ระเบียบที่ควรอ้างอิง: {source_reg}

คำตอบของ bot: {bot_reply}
แหล่งอ้างอิงที่ bot ให้: {sources_text}

ประเมินตามเกณฑ์ ตอบเป็น JSON:
{{
  "correctness": "correct|partially_correct|incorrect|no_data",
  "correctness_reason": "อธิบายสั้นๆ ว่าถูก/ผิดอย่างไร",
  "source_relevant": true/false,
  "conciseness": "good|verbose|too_short",
  "tone": "formal_correct|informal|wrong_tone",
  "score": 0-10
}}

เกณฑ์:
- correctness: ข้อมูลตรงกับคำตอบที่ถูกต้องหรือไม่ (no_data = bot บอกว่าไม่พบข้อมูล)
- source_relevant: แหล่งอ้างอิงตรงกับระเบียบที่ควรอ้างหรือไม่
- conciseness: ความกระชับของคำตอบ
- tone: ใช้ภาษาราชการ สุภาพ ถูกต้อง
- score: คะแนนรวม 0-10"""

    try:
        response = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=300,
            response_format={"type": "json_object"},
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        return {
            "correctness": "error",
            "correctness_reason": str(e),
            "source_relevant": False,
            "conciseness": "unknown",
            "tone": "unknown",
            "score": 0,
        }


def run_audit(use_existing_questions: bool = False, max_questions: int = None):
    """Run the full QA audit.

    Args:
        use_existing_questions: If True, reuse qa_questions.json instead of generating new ones.
        max_questions: If set, limit the number of questions to test.
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    audit_dir = os.path.join(os.path.dirname(__file__), "qa_audits")
    os.makedirs(audit_dir, exist_ok=True)

    print("=" * 60)
    print("SRT Chatbot QA Audit")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Output dir: qa_audits/{timestamp}_*")
    print("=" * 60)

    # Step 1: Get regulation samples
    print("\n[1/4] Loading regulation content...")
    samples = get_regulation_samples()
    print(f"  Found {len(samples)} regulations")

    # Step 2: Generate or load questions
    questions_path = os.path.join(os.path.dirname(__file__), "qa_questions.json")
    if use_existing_questions and os.path.exists(questions_path):
        print("\n[2/4] Loading existing questions from qa_questions.json...")
        with open(questions_path, "r", encoding="utf-8") as f:
            questions = json.load(f)
        print(f"  Loaded {len(questions)} questions")
    else:
        print("\n[2/4] Generating 100 questions...")
        questions = generate_questions(samples)
        print(f"  Generated {len(questions)} questions")
        with open(questions_path, "w", encoding="utf-8") as f:
            json.dump(questions, f, ensure_ascii=False, indent=2)

    if max_questions and max_questions < len(questions):
        questions = questions[:max_questions]
        print(f"  Limited to {max_questions} questions")

    # Step 3: Send to bot and evaluate
    print(f"\n[3/4] Testing bot with {len(questions)} questions...")
    results = []
    for i, q in enumerate(questions):
        question = q["question"]
        expected = q.get("expected_answer", "")
        source_reg = q.get("source_regulation", "")
        category = q.get("category", "unknown")

        # Ask bot
        bot_response = ask_bot(question)
        reply = bot_response.get("reply", "")
        sources = bot_response.get("sources", [])

        # Evaluate
        evaluation = evaluate_answer(question, expected, reply, source_reg, sources)

        result = {
            "id": i + 1,
            "question": question,
            "expected_answer": expected,
            "source_regulation": source_reg,
            "category": category,
            "bot_reply": reply,
            "bot_sources": sources,
            "evaluation": evaluation,
        }
        results.append(result)

        score = evaluation.get("score", 0)
        correctness = evaluation.get("correctness", "?")
        marker = "✓" if correctness == "correct" else ("△" if correctness == "partially_correct" else "✗")
        print(f"  [{i+1:3d}/{len(questions):3d}] {marker} score={score:2d} | {question[:50]}...")

        # Small delay to avoid rate limiting
        time.sleep(0.3)

    # Save full results (both in qa_audits/ and root for compatibility)
    results_path = os.path.join(audit_dir, f"{timestamp}_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    with open("qa_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Step 4: Generate report
    print("\n[4/4] Generating report...")
    report_path = os.path.join(audit_dir, f"{timestamp}_report.md")
    generate_report(results, report_path=report_path)
    print(f"\nDone! Report saved to: {report_path}")


def generate_report(results: list, report_path: str = "qa_audit_report.md"):
    """Generate markdown audit report."""
    total = len(results)

    # Aggregate stats
    scores = [r["evaluation"].get("score", 0) for r in results]
    avg_score = sum(scores) / len(scores) if scores else 0

    correctness_counts = {}
    conciseness_counts = {}
    tone_counts = {}
    category_scores = {}
    source_relevant_count = 0
    failed_questions = []
    partial_questions = []

    for r in results:
        ev = r["evaluation"]

        c = ev.get("correctness", "unknown")
        correctness_counts[c] = correctness_counts.get(c, 0) + 1

        con = ev.get("conciseness", "unknown")
        conciseness_counts[con] = conciseness_counts.get(con, 0) + 1

        tone = ev.get("tone", "unknown")
        tone_counts[tone] = tone_counts.get(tone, 0) + 1

        if ev.get("source_relevant", False):
            source_relevant_count += 1

        cat = r.get("category", "unknown")
        if cat not in category_scores:
            category_scores[cat] = []
        category_scores[cat].append(ev.get("score", 0))

        if c == "incorrect":
            failed_questions.append(r)
        elif c == "partially_correct":
            partial_questions.append(r)

    # Build report
    report = f"""# SRT Chatbot - QA Audit Report
## รายงานการตรวจสอบคุณภาพ Chatbot ระเบียบข้อบังคับการรถไฟแห่งประเทศไทย

**วันที่ทดสอบ:** {datetime.now().strftime('%d/%m/%Y %H:%M')}
**จำนวนคำถามทดสอบ:** {total} ข้อ
**Model:** GPT-4o-mini
**Embedding:** text-embedding-3-small

---

## 1. สรุปผลภาพรวม

| เกณฑ์ | ผลลัพธ์ |
|-------|---------|
| **คะแนนเฉลี่ย** | **{avg_score:.1f}/10** |
| ตอบถูกต้อง | {correctness_counts.get('correct', 0)}/{total} ({correctness_counts.get('correct', 0)/total*100:.0f}%) |
| ตอบถูกบางส่วน | {correctness_counts.get('partially_correct', 0)}/{total} ({correctness_counts.get('partially_correct', 0)/total*100:.0f}%) |
| ตอบผิด | {correctness_counts.get('incorrect', 0)}/{total} ({correctness_counts.get('incorrect', 0)/total*100:.0f}%) |
| ไม่พบข้อมูล | {correctness_counts.get('no_data', 0)}/{total} ({correctness_counts.get('no_data', 0)/total*100:.0f}%) |
| แหล่งอ้างอิงถูกต้อง | {source_relevant_count}/{total} ({source_relevant_count/total*100:.0f}%) |

---

## 2. ผลตามประเภทคำถาม

| ประเภทคำถาม | จำนวน | คะแนนเฉลี่ย |
|-------------|-------|-------------|
"""
    for cat, cat_scores in sorted(category_scores.items()):
        avg = sum(cat_scores) / len(cat_scores) if cat_scores else 0
        report += f"| {cat} | {len(cat_scores)} | {avg:.1f}/10 |\n"

    report += f"""
---

## 3. ความกระชับของคำตอบ

| ระดับ | จำนวน | สัดส่วน |
|-------|-------|---------|
| กระชับดี (good) | {conciseness_counts.get('good', 0)} | {conciseness_counts.get('good', 0)/total*100:.0f}% |
| ยาวเกินไป (verbose) | {conciseness_counts.get('verbose', 0)} | {conciseness_counts.get('verbose', 0)/total*100:.0f}% |
| สั้นเกินไป (too_short) | {conciseness_counts.get('too_short', 0)} | {conciseness_counts.get('too_short', 0)/total*100:.0f}% |

---

## 4. ภาษาและน้ำเสียง

| ระดับ | จำนวน | สัดส่วน |
|-------|-------|---------|
| ภาษาราชการถูกต้อง | {tone_counts.get('formal_correct', 0)} | {tone_counts.get('formal_correct', 0)/total*100:.0f}% |
| ไม่เป็นทางการ | {tone_counts.get('informal', 0)} | {tone_counts.get('informal', 0)/total*100:.0f}% |
| น้ำเสียงไม่เหมาะสม | {tone_counts.get('wrong_tone', 0)} | {tone_counts.get('wrong_tone', 0)/total*100:.0f}% |

---

## 5. คำถามที่ตอบผิด ({len(failed_questions)} ข้อ)

"""
    if failed_questions:
        for r in failed_questions:
            ev = r["evaluation"]
            report += f"""### ข้อ {r['id']}: {r['question']}
- **คำตอบที่ควรได้:** {r['expected_answer']}
- **คำตอบของ bot:** {r['bot_reply'][:200]}{'...' if len(r['bot_reply']) > 200 else ''}
- **สาเหตุ:** {ev.get('correctness_reason', '-')}
- **คะแนน:** {ev.get('score', 0)}/10

"""
    else:
        report += "ไม่มีคำถามที่ตอบผิด\n\n"

    report += f"""---

## 6. คำถามที่ตอบถูกบางส่วน ({len(partial_questions)} ข้อ)

"""
    if partial_questions:
        for r in partial_questions[:15]:  # Show max 15
            ev = r["evaluation"]
            report += f"""### ข้อ {r['id']}: {r['question']}
- **คำตอบที่ควรได้:** {r['expected_answer']}
- **คำตอบของ bot:** {r['bot_reply'][:200]}{'...' if len(r['bot_reply']) > 200 else ''}
- **ปัญหา:** {ev.get('correctness_reason', '-')}
- **คะแนน:** {ev.get('score', 0)}/10

"""
        if len(partial_questions) > 15:
            report += f"_(แสดง 15 จาก {len(partial_questions)} ข้อ ดูเพิ่มเติมใน qa_results.json)_\n\n"
    else:
        report += "ไม่มีคำถามที่ตอบถูกบางส่วน\n\n"

    report += """---

## 7. ข้อสังเกตและข้อเสนอแนะ

"""
    # Generate insights
    insights = []
    correct_pct = correctness_counts.get('correct', 0) / total * 100
    if correct_pct >= 80:
        insights.append(f"- **ความถูกต้องอยู่ในระดับดี** ({correct_pct:.0f}%) บอทสามารถตอบคำถามได้ถูกต้องส่วนใหญ่")
    elif correct_pct >= 60:
        insights.append(f"- **ความถูกต้องอยู่ในระดับปานกลาง** ({correct_pct:.0f}%) ยังมีโอกาสปรับปรุงได้")
    else:
        insights.append(f"- **ความถูกต้องต้องปรับปรุง** ({correct_pct:.0f}%) ต้องแก้ไขระบบ retrieval หรือ prompt")

    verbose_pct = conciseness_counts.get('verbose', 0) / total * 100
    if verbose_pct > 30:
        insights.append(f"- **คำตอบยาวเกินไป** ({verbose_pct:.0f}%) ควรปรับ prompt ให้ตอบกระชับขึ้น")

    no_data_pct = correctness_counts.get('no_data', 0) / total * 100
    if no_data_pct > 10:
        insights.append(f"- **บอทไม่พบข้อมูล** ({no_data_pct:.0f}%) อาจเกิดจาก retrieval ไม่แม่นยำ หรือ query rewriting ทำให้ค้นหาผิดเรื่อง")

    src_pct = source_relevant_count / total * 100
    if src_pct < 80:
        insights.append(f"- **แหล่งอ้างอิงไม่ตรง** ({100-src_pct:.0f}%) ควรปรับปรุงระบบ source filtering")

    # Category insights
    worst_cat = min(category_scores.items(), key=lambda x: sum(x[1])/len(x[1]) if x[1] else 10)
    best_cat = max(category_scores.items(), key=lambda x: sum(x[1])/len(x[1]) if x[1] else 0)
    if worst_cat[1]:
        worst_avg = sum(worst_cat[1]) / len(worst_cat[1])
        insights.append(f"- **ประเภทคำถามที่ตอบได้แย่ที่สุด:** {worst_cat[0]} (เฉลี่ย {worst_avg:.1f}/10)")
    if best_cat[1]:
        best_avg = sum(best_cat[1]) / len(best_cat[1])
        insights.append(f"- **ประเภทคำถามที่ตอบได้ดีที่สุด:** {best_cat[0]} (เฉลี่ย {best_avg:.1f}/10)")

    report += "\n".join(insights)

    report += f"""

---

## 8. การกระจายคะแนน

"""
    # Score distribution
    score_dist = {}
    for s in scores:
        bucket = s
        score_dist[bucket] = score_dist.get(bucket, 0) + 1

    report += "| คะแนน | จำนวน | กราฟ |\n"
    report += "|-------|-------|------|\n"
    for score_val in range(11):
        count = score_dist.get(score_val, 0)
        bar = "█" * count
        report += f"| {score_val:2d} | {count:3d} | {bar} |\n"

    report += f"""
---

_รายงานนี้สร้างโดยอัตโนมัติจากระบบ QA Audit_
_ข้อมูลผลลัพธ์ทั้งหมดอยู่ใน `qa_results.json`_
_รายการคำถามทั้งหมดอยู่ใน `qa_questions.json`_
"""

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    # Also save to root for compatibility
    with open("qa_audit_report.md", "w", encoding="utf-8") as f:
        f.write(report)


if __name__ == "__main__":
    reuse = "--reuse-questions" in sys.argv
    count = None
    for arg in sys.argv:
        if arg.startswith("--count="):
            count = int(arg.split("=")[1])
    run_audit(use_existing_questions=reuse, max_questions=count)
