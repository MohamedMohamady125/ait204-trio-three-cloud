"""Supabase persistence for the trio API. Tables live in the `trio`
schema; writes use the service-role key (RLS bypassed)."""

from __future__ import annotations

import os
from functools import lru_cache

from supabase import Client, create_client


@lru_cache(maxsize=1)
def client() -> Client:
    url = os.environ["SUPABASE_URL"]
    key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
    return create_client(url, key)


def trio():
    return client().schema("trio")


def project_ref() -> str:
    try:
        host = os.environ["SUPABASE_URL"].split("//", 1)[-1]
        return host.split(".")[0]
    except Exception:
        return "unknown"


def ping() -> bool:
    try:
        trio().table("inferences").select("id").limit(1).execute()
        return True
    except Exception:
        return False


def log_inference(input_hash: str, model_name: str, output: str,
                  latency_ms: float) -> None:
    """One row in inputs (idempotent) and one in inferences. The
    prompt text itself is never stored, only its hash."""
    trio().table("inputs").upsert({"input_hash": input_hash}).execute()
    trio().table("inferences").insert({
        "input_hash": input_hash,
        "model_name": model_name,
        "output": output[:2000],
        "latency_ms": round(latency_ms, 2),
    }).execute()


def benchmarks() -> list[dict]:
    """Refresh the materialized view, then read it."""
    trio().rpc("refresh_benchmarks", {}).execute()
    res = trio().table("benchmarks").select("*").execute()
    return res.data
