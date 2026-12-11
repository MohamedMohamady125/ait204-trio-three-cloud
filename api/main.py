"""FastAPI model tier: three transformer archetypes side by side.

BERT (encoder, masked LM) fills a masked token, GPT-2 (decoder,
causal LM) continues text, T5 (encoder-decoder, span corruption)
summarizes. A hand-written encoder block from src/transformer.py
powers the teaching endpoint. Every model call logs the input hash,
output, and server-side latency to Supabase before responding.

This service is the backend a classmate's TrioDeck interface calls:
documented at /docs, CORS-open.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from functools import lru_cache

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from api import db
from src.transformer import (TransformerEncoderBlock,
                             sinusoidal_positional_encoding)

TAGS = [
    {"name": "models", "description": "BERT fill-mask, GPT-2 "
     "continuation, T5 summarization. Each call is logged (hash, "
     "output, latency) to Supabase."},
    {"name": "teaching", "description": "The hand-written encoder "
     "block, returning its attention heatmap."},
    {"name": "data", "description": "Aggregated latency benchmarks "
     "from the Supabase materialized view."},
    {"name": "ops", "description": "Health and build metadata."},
]

app = FastAPI(
    title="Three-Cloud Transformer Trio API",
    description="BERT vs GPT-2 vs T5 on the same input, with a "
    "persistent latency log behind every comparison.",
    version="1.0.0",
    openapi_tags=TAGS,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # TrioDeck interfaces call this API
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text is empty or whitespace")
        return v


def _hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode()).hexdigest()


def _git_sha() -> str:
    sha = os.environ.get("RENDER_GIT_COMMIT") or os.environ.get("GIT_SHA")
    if sha:
        return sha
    try:
        return (subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode().strip())
    except Exception:
        return "unknown"


@lru_cache(maxsize=None)
def pipe(task: str, model: str):
    from transformers import pipeline
    return pipeline(task, model=model)


def _timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1000


# -------------------------------------------------------------- archetypes
@app.post("/bert_fillmask", tags=["models"])
def bert_fillmask(req: TextRequest) -> dict:
    """BERT (bidirectional encoder): fill the [MASK] token."""
    if "[MASK]" not in req.text:
        raise HTTPException(
            status_code=422,
            detail="include the literal token [MASK] in the text")
    try:
        out, latency = _timed(lambda: pipe(
            "fill-mask", "bert-base-uncased")(req.text, top_k=5))
    except Exception as exc:
        raise HTTPException(status_code=500,
                            detail=f"bert inference failed: {exc}")
    top = out[0]
    db.log_inference(_hash(req.text), "bert", top["token_str"], latency)
    return {
        "model": "bert-base-uncased",
        "top_prediction": top["token_str"],
        "filled_sequence": top["sequence"],
        "top5": [{"token": o["token_str"],
                  "score": round(o["score"], 4)} for o in out],
        "latency_ms": round(latency, 2),
        "input_hash": _hash(req.text),
    }


@app.post("/gpt2_continue", tags=["models"])
def gpt2_continue(req: TextRequest) -> dict:
    """GPT-2 (causal decoder): continue the text (greedy, 40 tokens)."""
    try:
        out, latency = _timed(lambda: pipe(
            "text-generation", "gpt2")(
                req.text, max_new_tokens=40, do_sample=False,
                pad_token_id=50256))
    except Exception as exc:
        raise HTTPException(status_code=500,
                            detail=f"gpt2 inference failed: {exc}")
    full = out[0]["generated_text"]
    continuation = full[len(req.text):].strip()
    db.log_inference(_hash(req.text), "gpt2", continuation, latency)
    return {
        "model": "gpt2",
        "continuation": continuation,
        "latency_ms": round(latency, 2),
        "input_hash": _hash(req.text),
    }


@app.post("/t5_summarize", tags=["models"])
def t5_summarize(req: TextRequest) -> dict:
    """T5 (encoder-decoder): summarize the paragraph."""
    try:
        out, latency = _timed(lambda: pipe(
            "summarization", "t5-small")(
                req.text, max_length=60, min_length=10,
                do_sample=False))
    except Exception as exc:
        raise HTTPException(status_code=500,
                            detail=f"t5 inference failed: {exc}")
    summary = out[0]["summary_text"].strip()
    db.log_inference(_hash(req.text), "t5", summary, latency)
    return {
        "model": "t5-small",
        "summary": summary,
        "latency_ms": round(latency, 2),
        "input_hash": _hash(req.text),
    }


# ---------------------------------------------------------------- teaching
D_TOY, HEADS_TOY, MAX_TOKENS = 32, 4, 12


@lru_cache(maxsize=1)
def toy_block() -> TransformerEncoderBlock:
    torch.manual_seed(42)
    block = TransformerEncoderBlock(D_TOY, HEADS_TOY)
    block.eval()
    return block


class EncoderRequest(TextRequest):
    positional_encoding: bool = Field(
        True, description="Add sinusoidal positional encoding before "
        "the block. Toggle off to see the block treat the words as "
        "an unordered set.")


@app.post("/encoder_attention", tags=["teaching"])
def encoder_attention(req: EncoderRequest) -> dict:
    """Run the hand-written encoder block on the words of a short
    input and return each head's attention matrix."""
    tokens = req.text.split()[:MAX_TOKENS]
    if len(tokens) < 2:
        raise HTTPException(status_code=422,
                            detail="give at least two words")
    # deterministic embedding per word: seeded by the word's hash
    embeds = []
    for w in tokens:
        g = torch.Generator().manual_seed(
            int(hashlib.sha256(w.lower().encode()).hexdigest()[:8], 16))
        embeds.append(torch.randn(D_TOY, generator=g))
    x = torch.stack(embeds).unsqueeze(0)
    if req.positional_encoding:
        x = x + sinusoidal_positional_encoding(len(tokens), D_TOY)

    def run():
        with torch.no_grad():
            toy_block()(x)
        return toy_block().attention.last_weights[0]  # heads x T x T

    weights, latency = _timed(run)
    db.log_inference(_hash(req.text), "encoder",
                     f"attention {len(tokens)}x{len(tokens)} "
                     f"x{HEADS_TOY} heads", latency)
    return {
        "tokens": tokens,
        "positional_encoding": req.positional_encoding,
        "n_heads": HEADS_TOY,
        "attention": [[[round(float(v), 5) for v in row]
                       for row in head] for head in weights],
        "latency_ms": round(latency, 2),
        "input_hash": _hash(req.text),
    }


# -------------------------------------------------------------------- data
@app.get("/benchmarks", tags=["data"])
def benchmarks() -> list[dict]:
    """Aggregated latency per model, from the Supabase materialized
    view (refreshed on read)."""
    try:
        return db.benchmarks()
    except Exception as exc:
        raise HTTPException(status_code=503,
                            detail=f"benchmarks unavailable: {exc}")


# --------------------------------------------------------------------- ops
@app.get("/healthz", tags=["ops"])
def healthz() -> dict:
    try:
        toy_block()(torch.zeros(1, 2, D_TOY))
        model_ok = True
    except Exception:
        model_ok = False
    supabase_ok = db.ping()
    if not (model_ok and supabase_ok):
        raise HTTPException(status_code=503, detail={
            "encoder_block": model_ok, "supabase": supabase_ok})
    return {"status": "ok", "encoder_block": model_ok,
            "supabase": supabase_ok}


@app.get("/version", tags=["ops"])
def version() -> dict:
    import transformers
    return {
        "git_sha": _git_sha(),
        "pytorch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "models": ["bert-base-uncased", "gpt2", "t5-small"],
        "supabase_project_ref": db.project_ref(),
    }
