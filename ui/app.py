"""TrioDeck: the customer-facing interface for the TrioFormer
service (Product 5B, individual tier).

Boundary: this process holds no model code and issues no SQL writes.
Every inference crosses the network to FastAPI; every Supabase write
happens server-side. This tier holds only the read-only anon key.
"""

from __future__ import annotations

import os
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st

matplotlib.use("Agg")


def _secret(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    if value:
        return value
    try:
        return st.secrets[name]
    except Exception:
        return default


API_URL = _secret("API_URL", "http://localhost:8000").rstrip("/")
SUPABASE_URL = _secret("SUPABASE_URL").rstrip("/")
SUPABASE_ANON_KEY = _secret("SUPABASE_ANON_KEY")

st.set_page_config(page_title="TrioDeck", page_icon="🔀", layout="wide")
st.title("TrioDeck: BERT vs GPT-2 vs T5, Side by Side")
st.caption("One paragraph in, three archetypes out, with honest "
           "latencies and a persistent log behind every comparison. "
           "All inference happens server-side.")

with st.sidebar:
    st.header("When to use each archetype")
    with st.expander("BERT (encoder)", expanded=False):
        st.markdown(
            "Use an encoder when the task is to **understand** text "
            "that already exists: classification, entity extraction, "
            "semantic search. Every token sees both directions of "
            "context at once, which is exactly what filling a mask "
            "demands, and why BERT cannot write anything new.")
    with st.expander("GPT-2 (decoder)"):
        st.markdown(
            "Use a decoder when the task is to **produce** text: "
            "drafting, continuation, dialogue. It only ever looks "
            "backward, so it generates naturally, but it pays latency "
            "per generated token, which the Compare tab makes "
            "visible.")
    with st.expander("T5 (encoder-decoder)"):
        st.markdown(
            "Use an encoder-decoder when the task **transforms** one "
            "text into another: summarization, translation, "
            "question answering. It reads with bidirectional "
            "attention and writes with a causal decoder, costing more "
            "compute than either half alone.")
    with st.expander("Hand-written encoder block"):
        st.markdown(
            "Use the teaching block to **see** attention itself: it "
            "is the same mechanism all three models above are built "
            "from, small enough to inspect head by head.")


def api_post(path: str, payload: dict, timeout: int = 120):
    """Returns (ok, data_or_message, end_to_end_ms). Never raises,
    never fabricates a result."""
    t0 = time.perf_counter()
    try:
        resp = requests.post(f"{API_URL}{path}", json=payload,
                             timeout=timeout)
    except requests.RequestException as exc:
        return False, (f"The model service could not be reached "
                       f"({type(exc).__name__}). It may be "
                       "cold-starting; try again in about a minute."), 0
    e2e = (time.perf_counter() - t0) * 1000
    if resp.status_code != 200:
        return False, f"API error {resp.status_code}: {resp.text[:300]}", e2e
    return True, resp.json(), e2e


def anon_benchmarks():
    if not (SUPABASE_URL and SUPABASE_ANON_KEY):
        return False, "Supabase credentials are not configured."
    try:
        resp = requests.get(
            f"{SUPABASE_URL}/rest/v1/benchmarks",
            params={"select": "*", "order": "hour.asc"},
            headers={"apikey": SUPABASE_ANON_KEY,
                     "Authorization": f"Bearer {SUPABASE_ANON_KEY}",
                     "Accept-Profile": "trio"},
            timeout=30)
    except requests.RequestException as exc:
        return False, f"Supabase could not be reached ({type(exc).__name__})."
    if resp.status_code != 200:
        return False, f"Supabase error {resp.status_code}."
    return True, resp.json()


(tab_concepts, tab_block, tab_bert, tab_gpt2, tab_t5, tab_compare,
 tab_history) = st.tabs(
    ["Concepts", "My Encoder Block", "BERT — Fill Mask",
     "GPT-2 — Continue Text", "T5 — Summarize", "Compare",
     "Latency History"])


# ---------------------------------------------------------------- Concepts
with tab_concepts:
    st.header("Multi-head attention, derived")
    st.markdown("From each token embedding $x_i$ we compute a query, "
                "key, and value per head $h$:")
    st.latex(r"q_i^{(h)} = W_Q^{(h)} x_i, \quad k_i^{(h)} = "
             r"W_K^{(h)} x_i, \quad v_i^{(h)} = W_V^{(h)} x_i")
    st.markdown("Each head attends with scaled dot-products. The "
                "$\\sqrt{d_k}$ matters: for unit-variance $q, k$, "
                "$\\mathrm{Var}(q \\cdot k) = d_k$, so unscaled logits "
                "have standard deviation $\\sqrt{d_k}$ and saturate "
                "the softmax; dividing restores standard deviation 1:")
    st.latex(r"""
        A_{ij}^{(h)} = \mathrm{softmax}_j\!\left(
        \frac{q_i^{(h)} \cdot k_j^{(h)}}{\sqrt{d_k}}\right),
        \qquad z_i^{(h)} = \sum_j A_{ij}^{(h)} v_j^{(h)}
    """)
    st.markdown("Worked example with $d_k = 64$: typical unscaled "
                "logits have standard deviation 8, so a pair of "
                "logits at one standard deviation apart, 8 and -8, "
                "softmax to 0.9999999 and 0.0000001: the gradient "
                "through every other position is dead. Scaled by "
                "$\\sqrt{64} = 8$, the same pair becomes 1 and -1, "
                "softmaxing to 0.88 and 0.12: sharp, but trainable.")
    st.markdown("The heads are concatenated and projected back:")
    st.latex(r"z_i = W_O\,[\,z_i^{(1)}; z_i^{(2)}; \dots; "
             r"z_i^{(H)}\,]")
    st.markdown("Splitting $d_{model}$ into $H$ subspaces costs no "
                "extra parameters and lets different heads learn "
                "different relations (syntax here, coreference "
                "there).")

    st.header("Positional encodings compared")
    st.table(pd.DataFrame({
        "Sinusoidal (used here)": [
            "Fixed sin/cos table added to embeddings",
            "None (zero parameters)",
            "Extrapolates to unseen lengths in principle",
            "Original Transformer, our encoder block",
        ],
        "Learned absolute": [
            "A trainable embedding per position",
            "seq_len x d_model parameters",
            "Cannot address positions beyond training length",
            "BERT, GPT-2",
        ],
        "Rotary (RoPE)": [
            "Rotates q and k by a position-dependent angle",
            "None (zero parameters)",
            "Encodes relative offsets; strong long-context behavior",
            "Llama-family and most modern decoders",
        ],
    }, index=["mechanism", "parameters", "length behavior",
              "who uses it"]))
    st.markdown("All three solve the same problem: pure attention is "
                "permutation-equivariant, proven by the unit test in "
                "`tests/test_transformer.py`, so order must be "
                "injected or the model reads a sentence as a bag of "
                "words.")


# ------------------------------------------------------- My Encoder Block
with tab_block:
    st.header("The hand-written encoder block, live")
    st.markdown("This calls `POST /encoder_attention` on the deployed "
                "service: the pre-norm block from `src/transformer.py` "
                "runs on your words and returns every head's "
                "attention matrix.")

    text_block = st.text_input("A short phrase (up to 12 words)",
                               value="the cat sat on the mat")
    use_pe = st.toggle("Add sinusoidal positional encoding",
                       value=True,
                       help="Off: the block treats your words as an "
                       "unordered set and attention depends only on "
                       "word identity.")
    if st.button("Run the block", type="primary") and text_block.strip():
        ok, data, e2e = api_post("/encoder_attention",
                                 {"text": text_block,
                                  "positional_encoding": use_pe})
        if not ok:
            st.error(data)
        else:
            st.session_state["block_result"] = (data, e2e)

    if "block_result" in st.session_state:
        data, e2e = st.session_state["block_result"]
        st.caption(f"Server-side {data['latency_ms']:.1f} ms, "
                   f"end-to-end {e2e:.0f} ms, positional encoding "
                   f"{'on' if data['positional_encoding'] else 'off'}.")
        tokens = data["tokens"]
        heads = data["attention"]
        cols = st.columns(len(heads))
        for h, (col, matrix) in enumerate(zip(cols, heads)):
            with col:
                fig, ax = plt.subplots(figsize=(3.4, 3.1))
                ax.imshow(np.asarray(matrix), cmap="viridis")
                ax.set_xticks(range(len(tokens)), tokens, rotation=90,
                              fontsize=7)
                ax.set_yticks(range(len(tokens)), tokens, fontsize=7)
                ax.set_title(f"head {h + 1}", fontsize=9)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
        st.markdown("Row $i$ shows where token $i$ looked. With "
                    "positional encoding off, repeated words (the two "
                    "'the') get identical rows: without order "
                    "information the block cannot tell them apart. "
                    "Toggle it on and their rows diverge.")


def model_tab(title: str, endpoint: str, help_text: str,
              default: str, render):
    st.header(title)
    st.markdown(help_text)
    text = st.text_area("Input", value=default, height=110,
                        key=f"in_{endpoint}")
    if st.button("Run", type="primary", key=f"btn_{endpoint}") \
            and text.strip():
        ok, data, e2e = api_post(endpoint, {"text": text})
        if not ok:
            st.error(data)
        else:
            st.session_state[f"res_{endpoint}"] = (data, e2e)
    if f"res_{endpoint}" in st.session_state:
        data, e2e = st.session_state[f"res_{endpoint}"]
        render(data)
        st.caption(f"Server-side latency {data['latency_ms']:.0f} ms "
                   f"(model compute, logged to Supabase), end-to-end "
                   f"{e2e:.0f} ms (what this browser waited). Logged "
                   f"as hash `{data['input_hash'][:12]}…`.")


# -------------------------------------------------------------- BERT tab
with tab_bert:
    def render_bert(d):
        st.success(f"Top prediction: **{d['top_prediction']}**")
        st.markdown(f"> {d['filled_sequence']}")
        st.table(pd.DataFrame(d["top5"]))

    model_tab(
        "BERT: fill the [MASK]", "/bert_fillmask",
        "Masked language modeling: BERT sees the whole sentence at "
        "once and reconstructs the hidden token from both directions. "
        "Include the literal token `[MASK]`.",
        "The capital of France is [MASK].", render_bert)


# -------------------------------------------------------------- GPT2 tab
with tab_gpt2:
    def render_gpt2(d):
        st.success("Continuation (greedy, 40 tokens):")
        st.markdown(f"> …{d['continuation']}")

    model_tab(
        "GPT-2: continue the text", "/gpt2_continue",
        "Causal language modeling: each new token is predicted from "
        "everything before it, one token at a time. That per-token "
        "loop is why generation is the slowest archetype here.",
        "The three transformer archetypes differ in one key way:",
        render_gpt2)


# ---------------------------------------------------------------- T5 tab
with tab_t5:
    def render_t5(d):
        st.success("Summary:")
        st.markdown(f"> {d['summary']}")

    model_tab(
        "T5: summarize", "/t5_summarize",
        "Text-to-text: the encoder reads the paragraph "
        "bidirectionally, the decoder writes a summary token by "
        "token. Paste a paragraph.",
        "The transformer architecture replaced recurrence with "
        "attention, letting every token attend to every other token "
        "in a single step. Encoders like BERT use bidirectional "
        "attention for understanding tasks. Decoders like GPT-2 use "
        "causal attention for generation. Encoder-decoders like T5 "
        "combine both to transform one sequence into another.",
        render_t5)


# ------------------------------------------------------------ Compare tab
with tab_compare:
    st.header("One input, three archetypes")
    st.markdown("The same paragraph goes to all three models. BERT "
                "needs a `[MASK]`; if yours has none, one is "
                "appended as a final cloze.")
    text_cmp = st.text_area(
        "Paragraph", height=110,
        value="Transformers changed natural language processing. The "
        "most important architectural idea they introduced is [MASK].")
    if st.button("Compare all three", type="primary") \
            and text_cmp.strip():
        bert_input = text_cmp if "[MASK]" in text_cmp \
            else text_cmp.rstrip() + " The key idea is [MASK]."
        results = {}
        with st.spinner("Running BERT, GPT-2, and T5 server-side..."):
            for name, path, payload in (
                    ("BERT", "/bert_fillmask", {"text": bert_input}),
                    ("GPT-2", "/gpt2_continue", {"text": text_cmp}),
                    ("T5", "/t5_summarize", {"text": text_cmp})):
                results[name] = api_post(path, payload)
        st.session_state["compare"] = results

    if "compare" in st.session_state:
        cols = st.columns(3)
        rows = []
        for col, (name, (ok, data, e2e)) in zip(
                cols, st.session_state["compare"].items()):
            with col:
                st.subheader(name)
                if not ok:
                    st.error(data)
                    continue
                if name == "BERT":
                    st.markdown(f"**{data['top_prediction']}**")
                    st.caption(data["filled_sequence"])
                elif name == "GPT-2":
                    st.markdown(f"…{data['continuation']}")
                else:
                    st.markdown(data["summary"])
                rows.append({"model": name,
                             "server latency_ms (logged)":
                                 round(data["latency_ms"], 1),
                             "end-to-end ms (browser waited)":
                                 round(e2e, 0)})
        if rows:
            st.subheader("Latency, both measurements")
            st.dataframe(pd.DataFrame(rows), hide_index=True,
                         use_container_width=True)
            st.caption("Server-side latency_ms is model compute "
                       "measured inside FastAPI and logged to "
                       "Supabase. End-to-end is what this browser "
                       "waited: it adds network transit, TLS, and "
                       "queueing, so it is always larger. They are "
                       "different numbers and labeled separately on "
                       "purpose.")


# ----------------------------------------------------- Latency History
with tab_history:
    st.header("Latency history (benchmarks view)")
    st.markdown("Read live from the Supabase `benchmarks` "
                "materialized view with the read-only anon key: "
                "median server-side latency per model, per hour.")
    ok, rows = anon_benchmarks()
    if not ok:
        st.error(rows)
    elif not rows:
        st.info("No benchmark rows yet. Run some comparisons first.")
    else:
        df = pd.DataFrame(rows)
        df["hour"] = pd.to_datetime(df["hour"])
        st.line_chart(df, x="hour", y="median_latency_ms",
                      color="model_name")
        st.dataframe(
            df.sort_values(["hour", "model_name"], ascending=[False, True])
            .rename(columns={"n_inferences": "n",
                             "median_latency_ms": "median ms",
                             "avg_latency_ms": "avg ms",
                             "min_latency_ms": "min ms",
                             "max_latency_ms": "max ms"}),
            hide_index=True, use_container_width=True)
        st.caption("GPT-2 is consistently the slowest: it decodes 40 "
                   "tokens sequentially while BERT scores one masked "
                   "position in a single forward pass. T5 sits "
                   "between: fewer parameters, but encoder plus "
                   "decoder both run. The log stores hashes and "
                   "latencies, never your text.")
