# Lossless self-speculative decoding for Ouro Models (looped LM)

> This is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp). Its original README is in [README-llama.cpp.md](README-llama.cpp.md).

Ouro runs the same stack of layers several times ("loops") for every token.
This branch uses that for speculative decoding without a second model:

- **Draft**: run only the first K loops (default K = 1) to propose up to G tokens.
- **Verify**: run all loops on the drafted tokens in one batch and keep the longest prefix that matches.

One context and one copy of the weights. In greedy mode the output is token-for-token identical to plain
greedy decoding with all loops. With sampling (`OURO_TEMP > 0`) every committed token is drawn from the
full-loop distribution, so the output distribution is the same as plain sampling.

## Based on

- Ouro support in llama.cpp comes from the open, not yet merged upstream PR
  [ggml-org/llama.cpp#29823](https://github.com/ggml-org/llama.cpp/pull/29823) by its author.
  This branch sits on that PR's first commit (`93badb4`) and is a fixed snapshot: it does not follow later
  upstream or PR changes.
- Our changes (7 commits on top): `llama_set_n_loops` (run fewer loops on request, for Ouro and Nanbeige),
  the `llama-ouro-spec` example, and a small CUDA graph-cache fix.

## Build

```sh
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j --target llama-ouro-spec
```

## Model

Convert an Ouro checkpoint from Hugging Face with `convert_hf_to_gguf.py`, then quantize if you like.
No weights are hosted here.
The weights are the same as on [Hugging Face](https://huggingface.co/ByteDance/Ouro-2.6B).

## Run

```sh
OURO_GAMMA=7 OURO_DRAFT_LOOPS=1 ./build/bin/llama-ouro-spec model.gguf prompts.txt out.jsonl
```

- `prompts.txt`: one prompt per line, `<id> <token id> <token id> ...` (already tokenized).
- `out.jsonl`: one line per prompt and draft length, with the generated tokens, timings and accepted-draft counts.

Or, in one command: tokenize the 10 sample GSM8K questions in `examples/ouro-spec/questions.txt`, run plain and
self-speculative decoding on them, and print the speedup and whether the outputs match:

```sh
cmake --build build --config Release -j --target llama-tokenize llama-ouro-spec
python3 examples/ouro-spec/compare.py -m model.gguf
```

Options (environment variables):

| variable | meaning | default |
|---|---|---|
| `OURO_GAMMA` | draft length per round, 0 = plain decoding | 0 |
| `OURO_GAMMAS` | comma list, run each prompt once per value | – |
| `OURO_DRAFT_LOOPS` | loops used by the draft | 1 |
| `OURO_DRAFT_PMIN` | stop drafting when the draft's top-1 prob is below this, 0 = off | 0 |
| `OURO_TEMP`, `OURO_TOP_K`, `OURO_TOP_P`, `OURO_SEED` | sampling; 0 = greedy | 0, 40, 0.95, 1 |
| `OURO_NPREDICT` | max new tokens | 256 |
| `OURO_NCTX` | context size | 2048 |
| `OURO_KV_Q8` | 1 = q8_0 K/V cache (turns on flash attention) | 0 |
| `OURO_UBATCH` | physical batch size | 512 |
| `OURO_TRACE` | 1 = log per token whether the K-loop and all-loop argmax agree (greedy only) | 0 |

## Results

Ouro-2.6B, one RTX 4080 Laptop GPU, batch 1, draft with 1 loop, G = 7,
GSM8K 4-shot, up to 256 new tokens.

Greedy (50 problems):

| model | plain decoding (tok/s) | self-spec (tok/s) | speedup | same output as plain | GSM8K accuracy plain / self-spec |
|---|---|---|---|---|---|
| Ouro-2.6B F16 | 17.53 | 35.39 | **2.02x** | 50/50 | 80% / 80% |
| Ouro-2.6B Q4_K_M | 37.64 | 61.46 | **1.63x** | 44/50 | 84% / 84% |

Sampling (F16, 20 problems, seed 1):

| temperature | plain (tok/s) | self-spec (tok/s) | speedup |
|---|---|---|---|
| 0.3 | 17.35 | 34.33 | 1.98x |
| 0.8 | 17.51 | 27.21 | 1.55x |
| 1.0 | 17.62 | 24.24 | 1.38x |

Note on "lossless": the verify step runs several rows in one batch, and the GPU kernels for a batch can
differ from single-row decoding in the last bits of the logits. Where two tokens are almost tied this can
flip the choice (the 6/50 differences for Q4_K_M above). With single-row batches
(`OURO_UBATCH=1`) the output matched plain decoding exactly in our checks.

## Limitations

- One sequence at a time; just a research example, not a server feature. This might be useful but needs more engineering tests.
- Depends on an unmerged PR; the API may change upstream.
- Only tested on NVIDIA GPUs (CUDA); not yet tested on other GPUs.

## Related work

Drafting with the early loops of a looped model is not new. See
[WaveFront Decoding](https://arxiv.org/abs/2609.23033) (Ha and Kim, 2026), which also
evaluates a draft-then-verify baseline, and
[LoopSpec](https://github.com/yichuan-w/loopspec). This repository is a small llama.cpp
implementation of draft-then-verify for Ouro. It does not claim a new method.

## License and credits

MIT, same as llama.cpp (see `LICENSE` at the repository root). Ouro model support by the author of PR #29823.
The coding was assisted by Claude Opus 5.5. I take full responsibility for this work.
