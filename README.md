# SRT Chatbot

Chrome Extension + RAG Backend สำหรับตอบคำถามเกี่ยวกับระเบียบข้อบังคับการรถไฟแห่งประเทศไทย

## Architecture

```
[Chrome Extension (Popup UI)]
        │
        ▼  HTTP POST /api/chat
[FastAPI Backend Server]
        │
   ┌────┴────┐
   ▼         ▼
[ChromaDB]  [OpenAI API]
(Vector DB)  (GPT-4o-mini + Embeddings)
```

## Setup

### 1. Install Python Dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 2. Configure Environment

สร้างไฟล์ `.env` ที่ root ของ project:

```
OPENAI_API_KEY="sk-proj-..."
```

### 3. Ingest PDF Data

```bash
cd backend
python ingest.py
```

### 4. Start Backend Server

```bash
cd backend
uvicorn main:app --reload
```

Server จะรันที่ `http://localhost:8000`

### 5. Load Chrome Extension

1. เปิด Chrome → `chrome://extensions`
2. เปิด Developer mode
3. คลิก "Load unpacked" → เลือก folder `extension/`
4. คลิก icon extension เพื่อเปิด chatbot

## API Endpoints

- `GET /api/health` - Health check
- `POST /api/chat` - ส่งคำถาม

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"วันหยุดพักผ่อนประจำปีมีกี่วัน"}'
```

## Tech Stack

- **Backend**: FastAPI, ChromaDB, OpenAI API (GPT-4o-mini + text-embedding-3-small)
- **Frontend**: Chrome Extension (Manifest V3)
- **Data Processing**: pypdf
