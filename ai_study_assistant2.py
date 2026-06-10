# ai_study_assistant2.py
# Full backend with T5 + Qwen fallback + RAG + ChatHistory + Ingestion

import os
import json
import uuid
import datetime
from pathlib import Path
from typing import List, Dict

# ---------------- MODEL PATHS ----------------
T5_MODEL_PATH = r"E:/My Projects/AI Study Assistant/New folder/t5_finetuned"
QWEN_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
# ---------------------------------------------

import torch
from transformers import (
    T5ForConditionalGeneration, T5TokenizerFast,
    AutoModelForCausalLM, AutoTokenizer
)

# Optional dependencies
try:
    from sentence_transformers import SentenceTransformer
    import faiss
except:
    SentenceTransformer = None
    faiss = None

try:
    from pypdf import PdfReader
except:
    PdfReader = None

try:
    import docx
except:
    docx = None

try:
    from pptx import Presentation
except:
    Presentation = None

try:
    from PIL import Image
    import pytesseract
except:
    Image = None
    pytesseract = None

device = "cuda" if torch.cuda.is_available() else "cpu"


# ======================================================
#                    MODEL LOADING
# ======================================================

_t5 = None
_t5_tok = None

def load_t5():
    global _t5, _t5_tok
    if _t5 is None:
        _t5_tok = T5TokenizerFast.from_pretrained(T5_MODEL_PATH)
        _t5 = T5ForConditionalGeneration.from_pretrained(T5_MODEL_PATH)
        _t5.to(device)
        _t5.eval()
    return _t5, _t5_tok


_qwen = None
_qwen_tok = None

def load_qwen():
    global _qwen, _qwen_tok
    if _qwen is None:
        _qwen_tok = AutoTokenizer.from_pretrained(QWEN_MODEL_NAME)
        _qwen = AutoModelForCausalLM.from_pretrained(
            QWEN_MODEL_NAME,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto"
        )
    return _qwen, _qwen_tok


# ======================================================
#                    GENERATION LOGIC
# ======================================================

def t5_answer(question, context=""):
    model, tok = load_t5()
    prompt = f"qa: question: {question}  context: {context}"
    inputs = tok(prompt, return_tensors="pt", truncation=True).to(device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_length=128,
            num_beams=4,
            early_stopping=True
        )

    return tok.decode(out[0], skip_special_tokens=True).strip()


def qwen_answer(question, context=""):
    model, tok = load_qwen()
    prompt = f"Question: {question}\nContext: {context}\nAnswer:"

    inputs = tok(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=180,
            temperature=0.4
        )

    return tok.decode(out[0], skip_special_tokens=True).strip()


def ask_ai(question, context=""):
    """Try T5 first, fallback to Qwen if needed."""
    t5_out = t5_answer(question, context)

    if not t5_out or t5_out.lower() in ["no answer", "none", "n/a", ""]:
        return qwen_answer(question, context)

    return t5_out


# ======================================================
#                    CHAT HISTORY
# ======================================================

class ChatHistory:
    def __init__(self, max_items=500):
        self.history = []
        self.max_items = max_items

    def add(self, role, text):
        self.history.append({
            "role": role,
            "text": text,
            "time": datetime.datetime.utcnow().isoformat()
        })
        if len(self.history) > self.max_items:
            self.history = self.history[-self.max_items:]

    def export_text(self):
        return "\n".join(
            f"[{h['time']}] {h['role'].upper()}:\n{h['text']}"
            for h in self.history
        )


# ======================================================
#                    FILE EXTRACTION
# ======================================================

def extract_text_from_pdf(path):
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)

def extract_text_from_docx(path):
    d = docx.Document(path)
    return "\n".join(p.text for p in d.paragraphs if p.text)

def extract_text_from_pptx(path):
    prs = Presentation(path)
    return "\n".join(
        shape.text for slide in prs.slides for shape in slide.shapes if hasattr(shape, "text")
    )

def extract_text_from_txt(path):
    return open(path, "r", encoding="utf-8", errors="ignore").read()

def extract_text_from_image(path):
    img = Image.open(path)
    return pytesseract.image_to_string(img)


# ======================================================
#                    TEXT CHUNKING
# ======================================================

import re

def clean_text(s):
    return re.sub(r"\s+", " ", s).strip()

def chunk_text(text, chunk_size=512, overlap=64):
    tokens = clean_text(text).split()
    chunks = []
    i = 0
    while i < len(tokens):
        chunks.append(" ".join(tokens[i:i + chunk_size]))
        i += chunk_size - overlap
    return chunks


# ======================================================
#               EMBEDDINGS + FAISS
# ======================================================

_embed = None

def embed_texts(texts):
    global _embed
    if _embed is None:
        _embed = SentenceTransformer("all-MiniLM-L6-v2")
    return _embed.encode(texts, convert_to_numpy=True, normalize_embeddings=True)

def create_faiss_index(dim):
    return faiss.IndexFlatIP(dim)

def build_index(chunks, save_path):
    vecs = embed_texts(chunks)
    idx = create_faiss_index(vecs.shape[1])
    idx.add(vecs)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    faiss.write_index(idx, save_path)
    return idx

def load_index(path):
    return faiss.read_index(path)

def load_metas(path):
    return json.load(open(path, "r", encoding="utf-8"))

def search_index(index, query, top_k=5):
    qv = embed_texts([query])
    return index.search(qv, top_k)


def retrieve_contexts(index, metas, question, top_k=5):
    d, idxs = search_index(index, question, top_k)
    return [metas[i]["text"] for i in idxs if i < len(metas)]


# ======================================================
#                    RAG SYSTEM
# ======================================================

def build_rag_prompt(question, contexts):
    ctx = "\n\n".join(contexts)
    return f"{ctx}\n\nQuestion: {question}\nAnswer:"


def rag_answer(question, index, metas, top_k=5):
    ctxs = retrieve_contexts(index, metas, question, top_k)
    return ask_ai(question, "\n".join(ctxs))


# ======================================================
#                    DOCUMENT INGESTION
# ======================================================

def ingest_document(path, index_path, meta_path, chunk_size=512, overlap=64):
    """Reads file, chunks it, builds FAISS index, saves metadata."""
    
    ext = Path(path).suffix.lower()

    if ext == ".pdf":
        text = extract_text_from_pdf(path)
    elif ext == ".docx":
        text = extract_text_from_docx(path)
    elif ext == ".pptx":
        text = extract_text_from_pptx(path)
    elif ext == ".txt":
        text = extract_text_from_txt(path)
    elif ext in [".png", ".jpg", ".jpeg"]:
        text = extract_text_from_image(path)
    else:
        raise ValueError("Unsupported file type: " + ext)

    text = clean_text(text)
    chunks = chunk_text(text, chunk_size, overlap)

    metas = []
    for i, c in enumerate(chunks):
        metas.append({
            "chunk_id": i,
            "text": c,
            "source": path
        })

    # Build FAISS
    idx = build_index([m["text"] for m in metas], index_path)

    # Save metas
    os.makedirs(os.path.dirname(meta_path), exist_ok=True)
    with open(meta_path, "w", encoding="utf8") as f:
        json.dump(metas, f, indent=2)

    return idx, metas


# ======================================================
#                 SUMMARIES AND NOTES
# ======================================================

def summarize_text(text, max_length=150):
    return ask_ai("summarize this:", text)

def generate_notes(text, style="bullet", max_length=200):
    return ask_ai("make notes:", text)
