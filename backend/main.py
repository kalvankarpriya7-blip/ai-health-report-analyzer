"""
AI Health Report Analyzer — Backend
====================================

FastAPI backend that:
  * Accepts a medical report (PDF or image)
  * Extracts text (pypdf for PDFs, pytesseract OCR for images)
  * Sends the text to Google Gemini for structured medical analysis
  * Persists reports in SQLite
  * Builds a per-report FAISS vector store for Retrieval-Augmented Generation
  * Exposes a RAG-backed Q&A endpoint that only answers from the uploaded report

Run with:
    uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import io
import json
import os
import shutil
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Generator

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Third-party parsing / OCR
import pypdf
from PIL import Image, UnidentifiedImageError
import pytesseract

# Gemini (new unified SDK — `google-generativeai` was fully sunset in 2026)
from google import genai
from google.genai import types as genai_types

# Groq (OpenAI-compatible chat-completions endpoint) — used as the primary
# text-generation provider since its free tier is far more generous than
# Gemini's (thousands of req/day vs. 20/day on some Gemini free-tier models).
from groq import Groq

# LangChain / RAG
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
# "gemini-flash-latest" is a Google-maintained alias that always points at the
# current stable Flash model, so it won't go stale the way a pinned version
# (e.g. gemini-1.5-flash) eventually does when Google retires that version.
GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
EMBEDDING_MODEL_NAME = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

# Groq is the primary text-generation provider (analysis + chat answers).
# Gemini is kept as an automatic fallback if Groq errors out (e.g. its own
# quota, or a transient outage) so a single provider hiccup doesn't take
# the whole app down.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# Optional: only needed on Windows if tesseract isn't on PATH.
# Set TESSERACT_CMD in your .env, e.g. C:\Program Files\Tesseract-OCR\tesseract.exe
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "")
if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

DB_PATH = os.getenv("DB_PATH", "health_reports.db")
VECTOR_STORE_DIR = os.getenv("VECTOR_STORE_DIR", "vectorstores")

CHUNK_SIZE = 700
CHUNK_OVERLAP = 150

os.makedirs(VECTOR_STORE_DIR, exist_ok=True)

_gemini_client: genai.Client | None = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
_groq_client: Groq | None = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None


# --------------------------------------------------------------------------
# FastAPI app
# --------------------------------------------------------------------------

app = FastAPI(title="AI Health Report Analyzer", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------
# Database helpers
# --------------------------------------------------------------------------

def init_db() -> None:
    """Create the reports table if it doesn't already exist."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                report_text TEXT NOT NULL,
                report_json TEXT NOT NULL,
                vector_path TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


@contextmanager
def get_db() -> Generator[sqlite3.Connection, None, None]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


init_db()


# --------------------------------------------------------------------------
# Pydantic models
# --------------------------------------------------------------------------

class AskAIRequest(BaseModel):
    report_id: int
    question: str


class AskAIResponse(BaseModel):
    answer: str
    report_id: int


# --------------------------------------------------------------------------
# Text extraction
# --------------------------------------------------------------------------

def extract_text_from_pdf(file_bytes: bytes) -> str:
    try:
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unreadable PDF file: {exc}") from exc

    text_parts: list[str] = []
    for page in reader.pages:
        try:
            extracted = page.extract_text() or ""
        except Exception:
            extracted = ""
        text_parts.append(extracted)

    return "\n".join(text_parts).strip()


def _preprocess_for_ocr(image: Image.Image) -> Image.Image:
    """
    Clean up a scanned/photographed report before handing it to Tesseract.
    Lab report scans are frequently low-res, slightly blurry, or have poor
    contrast — all of which cause exactly the kind of character-level
    garbling ("mg/dL" -> "moist", "High" -> "Hw") that makes the extracted
    text hard for both a human and an LLM to trust. Grayscale + upscaling +
    contrast stretch + a light sharpen materially improves OCR accuracy on
    this kind of document without adding any new dependencies.
    """
    from PIL import ImageOps, ImageFilter

    gray = ImageOps.grayscale(image)

    # Upscale small/medium images — Tesseract does noticeably better on
    # lab-report tables above ~300 DPI equivalent.
    width, height = gray.size
    if max(width, height) < 2000:
        scale = 2000 / max(width, height)
        gray = gray.resize((int(width * scale), int(height * scale)), Image.LANCZOS)

    gray = ImageOps.autocontrast(gray, cutoff=1)
    gray = gray.filter(ImageFilter.SHARPEN)
    return gray


def extract_text_from_image(file_bytes: bytes) -> str:
    try:
        image = Image.open(io.BytesIO(file_bytes))
        image.load()
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Unreadable image file.") from exc

    try:
        processed = _preprocess_for_ocr(image)
        # --psm 6: treat the image as a single uniform block of text, which
        # works well for lab-report tables (rows of test/value/range).
        # --oem 3: default LSTM engine.
        text = pytesseract.image_to_string(processed, lang="eng", config="--psm 6 --oem 3")

        # If preprocessing produced suspiciously little text, fall back to
        # OCR on the original image — preprocessing occasionally hurts on
        # already-clean images (e.g. photos of a plain printed page).
        if len((text or "").strip()) < 20:
            text = pytesseract.image_to_string(image, lang="eng")
    except pytesseract.TesseractNotFoundError as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "Tesseract OCR is not installed or not found on PATH. "
                "Install it and/or set TESSERACT_CMD in your .env file."
            ),
        ) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"OCR failed: {exc}") from exc

    return text.strip()


def extract_text(filename: str, file_bytes: bytes) -> str:
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    lower_name = filename.lower()
    if lower_name.endswith(".pdf"):
        text = extract_text_from_pdf(file_bytes)
    elif lower_name.endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff")):
        text = extract_text_from_image(file_bytes)
    else:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a PDF or an image (png/jpg/jpeg).",
        )

    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="Could not extract any text from the uploaded file.",
        )

    return text


# --------------------------------------------------------------------------
# Gemini analysis
# --------------------------------------------------------------------------

ANALYSIS_JSON_SCHEMA_EXAMPLE = {
    "summary": "string",
    "health_scores": {
        "overall": 0,
        "heart": 0,
        "blood": 0,
        "liver": 0,
        "kidney": 0,
    },
    "test_results": [
        {
            "test_name": "string",
            "value": "string",
            "unit": "string",
            "reference_range": "string",
            "status": "string",
            "explanation": "string",
        }
    ],
    "disease_risks": [
        {"disease": "string", "risk_level": "string", "explanation": "string"}
    ],
    "diet_suggestions": [
        {"condition": "string", "recommendation": "string"}
    ],
    "medical_dictionary": {"term": "definition"},
    "emergency_alert": {"is_critical": False, "message": "string"},
}


def build_analysis_prompt(report_text: str) -> str:
    schema_str = json.dumps(ANALYSIS_JSON_SCHEMA_EXAMPLE, indent=2)
    return f"""You are an expert medical report analyst AI assisting a health dashboard application.

Analyze the medical report text below and return a structured assessment.

STRICT OUTPUT RULES:
- Return ONLY valid JSON. No markdown, no code fences, no commentary outside the JSON.
- Follow this exact JSON shape (field names and nesting must match):

{schema_str}

- health_scores are integers from 0 to 100 (100 = excellent).
- status for each test_result should be one of: "Low", "Normal", "High", "Critical".
- risk_level should be one of: "Low", "Moderate", "High".
- If a category has no applicable data, return an empty list/object for it — do not omit the key.
- Set emergency_alert.is_critical to true only if a result indicates a genuinely urgent/dangerous finding.
- Do not provide a medical diagnosis; frame findings as informational, and note the user should consult a
  qualified clinician for interpretation and decisions.

MEDICAL REPORT TEXT:
---
{report_text}
---

Return only the JSON object.
"""


def _call_groq(prompt: str, json_mode: bool = False) -> str:
    if not GROQ_API_KEY or _groq_client is None:
        raise RuntimeError("Missing GROQ_API_KEY.")
    kwargs: dict[str, Any] = {}
    if json_mode:
        # Groq's OpenAI-compatible endpoint supports this response_format flag
        # on supported models to force valid JSON output.
        kwargs["response_format"] = {"type": "json_object"}
    completion = _groq_client.chat.completions.create(
        model=GROQ_MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        **kwargs,
    )
    return (completion.choices[0].message.content or "").strip()


def _call_gemini_raw(prompt: str, json_mode: bool = False) -> str:
    if not GEMINI_API_KEY or _gemini_client is None:
        raise RuntimeError("Missing GEMINI_API_KEY.")
    config = genai_types.GenerateContentConfig(
        response_mime_type="application/json" if json_mode else "text/plain",
    )
    response = _gemini_client.models.generate_content(
        model=GEMINI_MODEL_NAME,
        contents=prompt,
        config=config,
    )
    return (response.text or "").strip()


def call_llm(prompt: str, json_mode: bool = False) -> str:
    """Generate text using Groq first, falling back to Gemini if Groq fails
    (missing key, quota exhausted, transient error, etc.)."""
    errors: list[str] = []

    if GROQ_API_KEY:
        try:
            return _call_groq(prompt, json_mode=json_mode)
        except Exception as exc:
            print(f"[call_llm] Groq call FAILED: {type(exc).__name__}: {exc}")
            errors.append(f"Groq: {exc}")

    if GEMINI_API_KEY:
        try:
            return _call_gemini_raw(prompt, json_mode=json_mode)
        except Exception as exc:
            print(f"[call_llm] Gemini call FAILED: {type(exc).__name__}: {exc}")
            errors.append(f"Gemini: {exc}")

    if not errors:
        raise HTTPException(
            status_code=500,
            detail="No LLM provider configured. Set GROQ_API_KEY and/or GEMINI_API_KEY in your .env file.",
        )
    raise HTTPException(status_code=500, detail="LLM call failed on all providers: " + " | ".join(errors))


# Kept as an alias so any other code/tests referencing the old name still work.
call_gemini = call_llm


def parse_gemini_json(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()

    # Strip markdown code fences if the model added them despite instructions.
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Gemini returned invalid JSON: {exc}",
        ) from exc


def analyze_with_gemini(report_text: str) -> dict[str, Any]:
    prompt = build_analysis_prompt(report_text)
    raw = call_llm(prompt, json_mode=True)
    return parse_gemini_json(raw)


# --------------------------------------------------------------------------
# RAG (FAISS) helpers
# --------------------------------------------------------------------------

def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Missing GEMINI_API_KEY. Set it in your .env file.",
        )
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL_NAME, google_api_key=GEMINI_API_KEY)


def build_vector_store(report_id: int, report_text: str) -> str:
    """Chunk the report text, embed it, and persist a FAISS index to disk."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_text(report_text)
    if not chunks:
        raise HTTPException(status_code=500, detail="Failed to chunk report text for RAG.")

    documents = [Document(page_content=chunk) for chunk in chunks]

    try:
        embeddings = get_embeddings()
        vector_store = FAISS.from_documents(documents, embeddings)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to build vector store: {exc}") from exc

    vector_path = os.path.join(VECTOR_STORE_DIR, f"report_{report_id}_{uuid.uuid4().hex[:8]}")
    vector_store.save_local(vector_path)
    return vector_path


def load_vector_store(vector_path: str) -> FAISS:
    if not vector_path or not os.path.isdir(vector_path):
        raise HTTPException(
            status_code=404,
            detail="No vector database found for this report. Try re-analyzing it.",
        )
    try:
        embeddings = get_embeddings()
        return FAISS.load_local(
            vector_path, embeddings, allow_dangerous_deserialization=True
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load vector store: {exc}") from exc


def answer_from_report(report_id: int, question: str) -> str:
    with get_db() as conn:
        row = conn.execute(
            "SELECT vector_path FROM reports WHERE id = ?", (report_id,)
        ).fetchone()

    if row is None:
        raise HTTPException(status_code=404, detail="Report not found.")

    vector_store = load_vector_store(row["vector_path"])

    try:
        relevant_docs = vector_store.similarity_search(question, k=4)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {exc}") from exc

    context = "\n\n".join(doc.page_content for doc in relevant_docs)

    # Debug: print what was actually retrieved so retrieval problems are
    # visible in the backend console instead of silently producing
    # "I could not find this information in the uploaded report."
    print(
        f"[ask-ai] report_id={report_id} question={question!r} "
        f"retrieved_chunks={len(relevant_docs)} context_chars={len(context)}"
    )
    print(f"[ask-ai] context preview:\n{context[:800]}\n---end preview---")

    rag_prompt = f"""You are a careful medical report assistant. Answer the user's question using
ONLY the context below, which was extracted from their uploaded medical report via OCR/text
extraction. Do not use outside medical facts (e.g. don't cite reference ranges, guidelines, or
figures that aren't in the context), and do not invent test results that aren't present.

The context may contain OCR noise: garbled words, misread characters (e.g. "moist" likely means
"mg/dL", a stray "Hw" or "H" near a value likely means "High"), broken spacing, or stray symbols.
This is expected. Use your judgement to read past obvious OCR artifacts and identify the actual
test name, value, unit, and reference range being described, the same way a person skimming a
slightly messy scan would. If a value's status (High/Low/Normal) isn't explicitly labeled,
determine it yourself by comparing the value to the reference range shown in the context.

Only respond with the fallback below if the specific TEST or DATA POINT the user is asking about
genuinely does not appear anywhere in the context — not merely because the text around it is noisy,
and not merely because the context doesn't explain *why* a value is high/low.

If the user asks WHY a value is high/low/abnormal (a causal or explanatory question) and the test
itself IS present in the context: do NOT use the fallback. Instead, (1) state the value, its status,
and the reference range from the context, and (2) briefly explain, using general medical knowledge,
common reasons a value like this can be high/low — clearly labeled as general information, not a
diagnosis specific to this patient, and note that a doctor should be consulted for the actual cause.

Use the fallback ONLY when the test/value/topic itself is absent from the context entirely.

If the answer truly cannot be found in the context, respond EXACTLY with:
"I could not find this information in the uploaded report."

CONTEXT:
---
{context}
---

QUESTION: {question}

ANSWER:"""

    answer = call_llm(rag_prompt)
    print(f"[ask-ai] gemini returned answer_len={len(answer)!r} answer={answer[:300]!r}")
    return answer


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

@app.get("/")
def root() -> dict[str, str]:
    return {"status": "ok", "service": "AI Health Report Analyzer"}


@app.post("/analyze")
async def analyze_report(file: UploadFile = File(...)) -> dict[str, Any]:
    file_bytes = await file.read()
    report_text = extract_text(file.filename or "upload", file_bytes)

    parsed = analyze_with_gemini(report_text)

    with get_db() as conn:
        cursor = conn.execute(
            """
            INSERT INTO reports (filename, report_text, report_json, vector_path, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                file.filename,
                report_text,
                json.dumps(parsed),
                None,
                datetime.utcnow().isoformat(),
            ),
        )
        conn.commit()
        report_id = cursor.lastrowid

    # Build the FAISS vector store for RAG; if this fails, the report is
    # still saved and usable, just without AI chat support.
    try:
        vector_path = build_vector_store(report_id, report_text)
        with get_db() as conn:
            conn.execute(
                "UPDATE reports SET vector_path = ? WHERE id = ?",
                (vector_path, report_id),
            )
            conn.commit()
    except HTTPException as exc:
        print(f"[analyze] report_id={report_id} vector store build FAILED: {exc.detail}")
        vector_path = None

    parsed["report_id"] = report_id
    parsed["filename"] = file.filename
    parsed["vector_ready"] = vector_path is not None
    return parsed


@app.get("/history")
def history() -> list[dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, filename, report_json, created_at, vector_path FROM reports ORDER BY created_at DESC"
        ).fetchall()

    results = []
    for row in rows:
        try:
            data = json.loads(row["report_json"])
        except json.JSONDecodeError:
            data = {}
        results.append(
            {
                "id": row["id"],
                "filename": row["filename"],
                "created_at": row["created_at"],
                "vector_ready": bool(row["vector_path"]),
                "data": data,
            }
        )
    return results


@app.get("/report/{report_id}")
def get_report(report_id: int) -> dict[str, Any]:
    with get_db() as conn:
        row = conn.execute(
            "SELECT id, filename, report_text, report_json, created_at, vector_path FROM reports WHERE id = ?",
            (report_id,),
        ).fetchone()

    if row is None:
        raise HTTPException(status_code=404, detail="Report not found.")

    try:
        data = json.loads(row["report_json"])
    except json.JSONDecodeError:
        data = {}

    return {
        "id": row["id"],
        "filename": row["filename"],
        "report_text": row["report_text"],
        "created_at": row["created_at"],
        "vector_ready": bool(row["vector_path"]),
        "data": data,
    }


@app.delete("/report/{report_id}")
def delete_report(report_id: int) -> dict[str, Any]:
    with get_db() as conn:
        row = conn.execute(
            "SELECT vector_path FROM reports WHERE id = ?", (report_id,)
        ).fetchone()

        if row is None:
            raise HTTPException(status_code=404, detail="Report not found.")

        conn.execute("DELETE FROM reports WHERE id = ?", (report_id,))
        conn.commit()

    vector_path = row["vector_path"]
    if vector_path and os.path.isdir(vector_path):
        shutil.rmtree(vector_path, ignore_errors=True)

    return {"status": "deleted", "report_id": report_id}


@app.post("/ask-ai", response_model=AskAIResponse)
def ask_ai(payload: AskAIRequest) -> AskAIResponse:
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    answer = answer_from_report(payload.report_id, payload.question)
    return AskAIResponse(answer=answer, report_id=payload.report_id)