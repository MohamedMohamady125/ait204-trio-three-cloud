# Model Card: The Three Archetypes

All three models are served as published by their authors, with no
fine-tuning: the product's point is comparing the archetypes
themselves.

## bert-base-uncased (encoder, masked language modeling)
- 110M parameters, 12 layers, bidirectional self-attention.
- Pre-training: masked language modeling plus next-sentence
  prediction on BooksCorpus and English Wikipedia (Devlin et al.,
  2018). License: Apache 2.0.
- Served task: fill the literal `[MASK]` token, returning the top 5
  candidates with scores.
- Natively good at: understanding tasks, because every token sees
  both directions of context. Cannot generate text.

## gpt2 (decoder, causal language modeling)
- 124M parameters, 12 layers, causal (left-to-right) self-attention.
- Pre-training: next-token prediction on WebText (Radford et al.,
  2019). License: MIT.
- Served task: greedy continuation, 40 new tokens.
- Natively good at: open-ended generation. Each token attends only
  backward, so generation is natural but per-token decoding makes
  long outputs pay latency linearly.

## t5-small (encoder-decoder, span corruption)
- 60M parameters, 6 encoder + 6 decoder layers.
- Pre-training: span-corruption denoising on C4, every task cast as
  text-to-text (Raffel et al., 2020). License: Apache 2.0.
- Served task: summarization (the pipeline prepends `summarize:`).
- Natively good at: sequence-to-sequence transformations, reading
  with a bidirectional encoder and writing with a causal decoder.

## Known limitations, all three
- English-centric training data; quality degrades off-distribution.
- GPT-2 in particular can produce false or offensive continuations;
  outputs are logged verbatim to the `inferences` table, so anyone
  running comparisons should treat outputs as unreviewed model text.
- None of these models is instruction-tuned; they demonstrate
  architecture behavior, not assistant behavior.

## Data handling
The `inputs` table stores only the SHA-256 hash of each prompt. The
`inferences` table stores the model name, the model output, the
server-side latency, and the timestamp. The prompt text itself is
deliberately never persisted.
