# TrioFormer: A Side-by-Side Transformer Inference Service (CST-435 / AIT-204)

**Name:** Mohamed Mohamady (solo submission)
**GitHub:** https://github.com/MohamedMohamady125/ait204-trio-three-cloud
**API URL (FastAPI tier):** https://api-production-2bcce0e8.up.railway.app
**Hosting note:** The FastAPI service runs on Railway instead of Render.com. My Render account was auto-suspended at signup before any deploy; an appeal is filed. A ready `render.yaml` deploys the identical Docker service to Render once the account is restored.
**Supabase project ref:** `miegngdzxmipbnldwrbn` (tables in the dedicated `trio` schema; the free tier caps active projects at two, so assignments share one project with isolated schemas)
**Migrations:** [`db/migrations/`](db/migrations/)
**Product Presentation (video):** (link added after recording)
**Engineering Report:** in this README, [Engineering Report](#engineering-report) below
**Interactive docs:** https://api-production-2bcce0e8.up.railway.app/docs
**TrioDeck interface (Product 5B):** https://ait204-trio-three-cloud-lbbs8ptda7kgwqsvwybvpn.streamlit.app; code in [`ui/app.py`](ui/app.py), targets this repository's Railway service above

## Pitch: the L&D customer scenario

A learning-and-development team is briefing engineering leadership on
"what kind of transformer fits which job." They want a single hosted
demo that, given a paragraph, simultaneously fills a masked token
with BERT, continues the text with GPT-2, and summarizes it with T5;
a side-by-side latency comparison so the cost story is honest; and a
persistent log of every comparison so their recommendation is built
from real numbers. This product is that demo and the data behind it:
three archetypes behind one API, a hand-written encoder block for the
teaching tab, and a Supabase audit trail where every inference lands
with its hash, output, and server-side latency. No template
repository URL was provided with the assignment, so the three-cloud
layout was built from scratch following the required structure.

## Architecture

```
TrioDeck interface (ui/app.py on Streamlit Cloud, Product 5B)
   │  HTTPS JSON → /bert_fillmask /gpt2_continue /t5_summarize
   │               /encoder_attention /benchmarks
   ▼
FastAPI on Railway (api/main.py, src/transformer.py)
   │  service-role key: write inputs + inferences, refresh benchmarks
   ▼
Supabase Postgres, trio schema (inputs, inferences, benchmarks matview)
```

## Repository layout

| Path | Purpose |
|---|---|
| `db/migrations/001_init.sql` | `inputs`, `inferences`, `benchmarks` materialized view, read-only RLS |
| `db/migrations/002_benchmarks_over_time.sql` | Benchmarks aggregated per model per hour, with medians |
| `src/transformer.py` | Typed, documented: scaled dot-product attention, multi-head attention, sinusoidal positional encoding, pre-norm encoder block |
| `tests/test_transformer.py` | Shape, softmax rows, √d variance, gradient flow, permutation equivariance |
| `train/benchmark.py` | Hand-written block vs `torch.nn.TransformerEncoderLayer`, matched init |
| `api/` | FastAPI: 4 model/teaching endpoints + `/benchmarks`, `/healthz`, `/version` |
| `ui/app.py` | TrioDeck (Product 5B): 7 tabs, dual latency reporting |
| `MODELS.md` | Model card for the three pretrained archetypes |
| `.github/workflows/` | CI (unit tests on push) and a daily keep-alive ping |

## Run locally

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest                                  # unit tests, no network needed
python train/benchmark.py               # loss curves + timing
export SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=...
uvicorn api.main:app --reload --port 8000
# interface tier:
export API_URL=http://localhost:8000 SUPABASE_ANON_KEY=...
streamlit run ui/app.py
```

## The hand-written block, verified and benchmarked

Five pytest unit tests cover the required properties: output shape
equals input shape; attention rows are softmax distributions summing
to 1; the √d scaling keeps logit variance at 1 (for unit-variance
q, k, Var(q·k) = d, verified numerically at d = 256); gradients
reach every parameter and the input; and the block is
permutation-equivariant exactly until sinusoidal positional encoding
is added. CI runs them on every push.

Benchmark against `torch.nn.TransformerEncoderLayer` under matched
initialization (same seed, d_model 64, 4 heads, ff 256, pre-norm,
GELU, identical 49,984 parameters each): after 300 steps on the same
synthetic regression, final MSE 0.0186 (hand-written) vs 0.0180
(built-in), curves overlapping (`docs/report/benchmark_loss.png`);
single-step forward+backward timing 7.5 ms vs 4.4 ms per step. Same
math, same convergence; the built-in wins wall-clock through fused
kernels.

![Benchmark loss curves](docs/report/benchmark_loss.png)

---

## Engineering Report

### The three archetypes, compared

**What each is natively good at.** BERT is an encoder: every token
attends in both directions at once, which is exactly the shape of an
understanding task. Filling `[MASK]` is its pre-training objective
performed live, and the same bidirectional reading powers
classification and extraction; the price is that it cannot generate.
GPT-2 is a decoder: strictly causal attention makes next-token
prediction natural, so it continues text fluently, but it never sees
the right context of any token and it must emit tokens one at a
time. T5 is an encoder-decoder trained with span corruption: it
reads bidirectionally and writes causally, the right shape for
transforming one sequence into another, summarization here, at the
cost of running both stacks.

**Compute profile, from the Supabase numbers.** The `benchmarks`
materialized view (live at `GET /benchmarks`, aggregated from the
`inferences` log) shows, for the current collection hour: BERT
median 241 ms (minimum 101 ms warm), T5 median 1,156 ms, GPT-2
median 2,385 ms, and the hand-written toy encoder 28 ms. The
ordering is architectural, not accidental. BERT scores one masked
position in a single forward pass over a short sequence. GPT-2 pays
one full forward pass per generated token, 40 of them here, so it
costs roughly twenty times BERT despite a similar parameter count
(124M vs 110M). T5 sits between: at 60M parameters it is the
smallest model, but encoder plus a ~50-token decode put it at five
times BERT. The maxima tell the deployment story: each model's first
request pays its weight-loading cost (BERT 6,970 ms, GPT-2 5,290 ms,
T5 2,856 ms), then settles.

Translated to cost: on one free CPU container, the measured medians
support roughly four BERT classifications per second, but under one
GPT-2 continuation and under one T5 summary per second per worker.
Whoever budgets this product should scale generation horizontally
and leave understanding tasks on a single box.

**A realistic use case for each.** BERT: triaging inbound support
tickets by topic and urgency, thousands per hour, where 100 ms
bidirectional understanding at zero marginal cost beats any
generative model. GPT-2 (or a modern descendant): drafting reply
suggestions an agent edits, where fluent generation matters and a
2-second latency hides behind a human's reading speed. T5: the daily
digest that compresses each long ticket thread into two sentences, a
pure sequence-to-sequence transformation running as a batch job
where per-item latency is irrelevant.

### Reflection: the lowered bar

This product is thin by design: three industrial-strength pretrained
models, a hand-written block for teaching, and about six hundred
lines of glue. That thinness is the finding. One student on free-tier
clouds can now ship, in days, a hosted service wrapping models that
cost millions of dollars of compute to pre-train. The bar to
shipping a transformer-powered tool has collapsed; the bar to
shipping one responsibly has not moved. The responsibilities that
arrive with the lowered bar are exactly the ones the big labs used
to hold alone: knowing what the models were trained on, labeling
machine text as machine text, logging enough to audit behavior
without logging so much that the log becomes surveillance.

The `inferences` table is where that choice is concrete. It records
the model name, the model's output, the server-side latency, and the
SHA-256 hash of the prompt, with a timestamp. It deliberately does
not record the prompt text, the caller's identity, or their network
address. The hash lets the L&D team count repeats and join
comparisons to inputs without the log ever containing what anyone
typed; the recorded outputs are model text, kept because auditing
what the models said is the point of the product. The asymmetry is
intentional: we audit the models, not the people.

### Worldview reflection

"Everyone to whom much was given, of him much will be required"
(Luke 12:48, ESV). Much was given here, literally: three pretrained
models, free hosting, a week of work standing on millions of hours
of other people's compute and data. The responsibility I accept by
shipping this is honest measurement and honest storage: the latency
numbers leadership will quote come from a persistent log anyone can
re-derive, cold starts and all, and that log holds hashes rather
than people's words. The responsibility I am deferring, and naming
as deferred rather than pretending it is handled, is content
accountability: GPT-2 will happily continue a prompt into text that
is false or offensive, and this service records such output without
filtering, rating, or warning beyond a note in MODELS.md. A real
deployment would need output moderation and a usage policy before
the demo became a product. Deferral with a name on it is the
difference between a backlog item and a blind spot.

*(Report word count: ~850)*

## Tests

```bash
pytest tests/ -v    # also run by CI on every push
```

- Output shape preserved through the encoder block
- Attention weights are row-stochastic (softmax over keys)
- √d scaling holds logit variance at 1 (the variance argument, tested)
- Gradient flows end-to-end to every parameter and the input
- Permutation-equivariant without positional encoding, not with it

---

## TrioDeck Interface (Product 5B, individual)

The customer-facing tier lives in [`ui/app.py`](ui/app.py) and
deploys to Streamlit Community Cloud. It targets this repository's
deployed Railway service (https://api-production-2bcce0e8.up.railway.app)
and this Supabase project (`miegngdzxmipbnldwrbn`, `trio` schema).

**Secrets:** the FastAPI base URL and the Supabase anon key are read
from Streamlit secrets (`.streamlit/secrets.toml` locally, the
Streamlit Cloud secrets manager when deployed). No key is committed;
the service-role key never appears in the Streamlit tier.

**Boundary verification:** the Streamlit tier holds no model code
and issues no SQL writes. Every inference crosses the network to
FastAPI; every Supabase write happens server-side. The interface's
only database access is an anon-key SELECT on the `benchmarks`
view. It degrades gracefully: unreachable or cold services surface
as errors, never as fabricated or cached results presented as live.

**Tabs:** Concepts (multi-head attention derived, with the variance
argument for √d and a worked d=64 example; sinusoidal vs learned vs
rotary positional encodings), My Encoder Block (live `/encoder_attention`
heatmaps per head, with a positional-encoding toggle), BERT — Fill
Mask, GPT-2 — Continue Text, T5 — Summarize, Compare (one input,
three outputs, server-side and end-to-end latency labeled
separately), Latency History (anon-key chart of the benchmarks view,
median per model per hour). Every tab has a "When to use this
archetype" sidebar paragraph.

### Deployment Reflection (Product 5B)

Measurement: on the deployed stack, the first request after a fresh
deploy took 7.8 seconds end-to-end, of which 6,970 ms was
server-side `latency_ms`: that is the cold start, dominated by BERT's
weights loading into memory on the first call (GPT-2's first call
paid 5,290 ms, T5's 2,856 ms). Warm, the gap between the two numbers
is steady: a warm BERT call measures about 101 ms server-side while
the browser waits roughly 540 ms. The ~440 ms difference is
everything the server-side timer cannot see: network transit from my
machine to Railway's edge, TLS negotiation, request and response
serialization, and edge queueing. Reporting both numbers, labeled,
is the only honest way to answer "how fast is it," because the
customer lives on the browser side of that gap.

Architecture: the three-cloud split made local iteration harder than
a single Streamlit process; every change to the inference path needs
a container rebuild and redeploy before the interface can see it,
and secrets exist in three places instead of zero. What it made
possible is the product itself: a classmate's TrioDeck can target my
API with one URL, the audit log survives every redeploy of either
tier, and the interface can fail honestly while the data stays safe
server-side.

Worldview: the number easiest to hide was GPT-2's 2,385 ms median,
an order of magnitude worse than BERT and the ugliest bar on the
chart; a kinder dashboard would show averages without cold starts
and let generation look snappy. It stays, cold starts and all,
because the latency history is the cost story leadership will
repeat. "A false balance is an abomination to the LORD, but a just
weight is his delight" (Proverbs 11:1, ESV).

## Individual contribution evidence

Completed as a solo submission; every task below is my own work.

- Authored and applied the SQL migrations (`inputs`, `inferences`, `benchmarks` materialized view with hourly medians, read-only RLS)
- Wrote `src/transformer.py`: typed, documented scaled dot-product attention, multi-head attention, sinusoidal positional encoding, pre-norm encoder block
- Wrote the five pytest unit tests (the four required plus the √d variance test) and the CI workflow that runs them
- Benchmarked the hand-written block against `torch.nn.TransformerEncoderLayer` under matched initialization (loss curves, timing, parameter counts)
- Built the FastAPI service: `/encoder_attention` with positional-encoding toggle, `/bert_fillmask`, `/gpt2_continue`, `/t5_summarize`, `/benchmarks`, `/healthz`, `/version`, each model call logging hash, output, and latency before responding
- Deployed the API (Docker with all three models baked in) and the Supabase tier; collected the live latency data cited above
- Built and deployed the TrioDeck interface (Product 5B): seven tabs, dual latency reporting, graceful failure, anon-key-only data access
- Wrote MODELS.md, the engineering report, both reflections, and this README
- Recorded the product presentation video
