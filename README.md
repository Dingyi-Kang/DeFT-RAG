# DeFT-RAG

**Decomposing Multi-Hop Questions into Self-Contained Sub-Questions with Reusable Answers**

Dingyi Kang and Bingzhe Li, University of Texas at Dallas

**Paper:** [arXiv:2610.37826](https://arxiv.org/abs/2610.37826)

[![Papers with Code: SOTA on 2WikiMultiHopQA](https://paperswithcode.co/api/v1/papers/2610.37826/leaderboard-badge.svg?eval=50709&live=1)](https://paperswithcode.co/api/v1/papers/2610.37826/leaderboard-badge-link?eval=50709)
[![Papers with Code: SOTA on MuSiQue](https://paperswithcode.co/api/v1/papers/2610.37826/leaderboard-badge.svg?eval=50708&live=1)](https://paperswithcode.co/api/v1/papers/2610.37826/leaderboard-badge-link?eval=50708)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/tradeoff_dark.png">
    <img src="assets/tradeoff_light.png" alt="Average accuracy against mean time per question for DeFT-RAG v2 and 14 baselines: DeFT-RAG v2 is in the top-left corner, the most accurate and the fastest" width="100%">
  </picture>
</p>

*DeFT-RAG v2 against 14 baselines, averaged over MuSiQue, 2WikiMultiHopQA and HotpotQA (1,000 questions each, same 4-bit Qwen3.6 backbone and judge for every method): 0.786 accuracy at 2.2 seconds per question, against 0.731 at 9.7 seconds for the most accurate baseline (Self-Ask). Full table [below](#deft-rag-v2-more-accurate-and-faster-december-2026).*

<p align="center">
  <img src="assets/overview.png" alt="Overview of DeFT-RAG" width="100%">
</p>

*Overview of DeFT-RAG on an example question. The LLM performs only three fine-grained tasks (blue): writing one self-contained sub-question, answering a question from retrieved passages, and answering the original question from the QA table. A fine-tuned decision model (DM) makes every decision (orange). The QA table, updated by rules, holds the QA pairs found for the question; the QA cache holds those found for other questions, so the first sub-question here is answered from the cache without retrieval or an LLM call.*

## Overview

DeFT-RAG is a retrieval-augmented generation (RAG) framework for multi-hop question answering. Multi-hop questions require chaining facts spread across several documents through intermediate entities that the question never mentions. DeFT-RAG is built on three components:

1. **Incremental decomposition into self-contained sub-questions.** The LLM generates one sub-question at a time from the original question and the sub-questions answered so far with their answers (*QA pairs*), until these QA pairs are enough to answer the original question. Each sub-question names every entity it asks about and does not depend on the answer to any other sub-question, so nothing has to be planned in advance, no dependencies are tracked, and no sub-question is ever rewritten.
2. **Fine-grained tasks outside the LLM.** A QA table, updated by rules, keeps track of what is known, and a lightweight fine-tuned decision model (DM) makes the decisions: which retrieved passages are relevant, whether a question's passages contain everything needed to answer it, how many hops the question needs (estimated from the question alone), and whether the QA pairs found are enough. A question is answered directly when its passages are sufficient and it needs at most two hops. The LLM only writes sub-questions and answers questions, each from a short input.
3. **QA cache.** Because a self-contained sub-question has the same meaning whichever question it was written for, its answer is cached and reused when a later question asks a sub-question with the same meaning, which saves retrieval and LLM calls.

## DeFT-RAG v2: more accurate and faster (December 2026)

DeFT-RAG v2 is the default code on `main`. It keeps the method of the paper and makes it faster with four changes:

- **Single-pass decision model.** One request to the DM judges all retrieved passages of a step at once (each passage's yes/no is read at its own position in one prompt), instead of one prompt per passage. This needs the new DM, [Dingy-Kang/DeFT-RAG-DM-4B-single](https://huggingface.co/Dingy-Kang/DeFT-RAG-DM-4B-single), fine-tuned on that format, and its server in `dm_serving/`.
- **Top-20 retrieval.** Every step retrieves and judges 20 passages instead of 10 (still one DM request); the passage filter rules are unchanged.
- **No retry after an empty sub-question answer.** The sub-question counts as failed and the loop moves on.
- **Fallback from the gate's passages.** When the loop ends without enough QA pairs, the answer comes from the passages the gate already judged, with no new DM request.

Every prompt to the LLM is unchanged. The code of the paper is kept as the git tag [`arxiv-v1`](https://github.com/Dingyi-Kang/DeFT-RAG/tree/arxiv-v1), and `DEFTRAG_SPEED=""` restores its loop.

**Results.** 1,000 questions per benchmark, 13 baselines rerun on the same server: Qwen3.6-35B-A3B quantized to 4 bits (AWQ) on vLLM 0.32.0, reasoning off, one request at a time, the same embedder (Qwen3-Embedding-4B) and the same 3,072-token output limit for every method. **Acc** is LLM-judged accuracy (SimpleQA judge prompt, judged by Qwen3.8-27B, a different model from the backbone). **s** is the mean time per question in seconds, end to end: retrieval, the DM and every LLM call. Best in **bold**, second best <u>underlined</u>.

| Method | MuSiQue Acc | MuSiQue s | 2Wiki Acc | 2Wiki s | HotpotQA Acc | HotpotQA s | Avg Acc | Avg s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No retrieval | 0.207 | 7.76 | 0.412 | <u>2.69</u> | 0.418 | 4.03 | 0.346 | 4.83 |
| Vanilla RAG | 0.392 | 7.94 | 0.677 | 5.64 | 0.799 | <u>2.68</u> | 0.623 | 5.42 |
| RAG + rerank | 0.416 | 8.44 | 0.674 | 5.46 | 0.826 | 2.82 | 0.639 | 5.57 |
| IRCoT | 0.476 | 18.49 | 0.798 | 9.02 | 0.822 | 6.93 | 0.699 | 11.48 |
| Self-Ask | <u>0.559</u> | 15.76 | 0.825 | 4.62 | 0.809 | 8.79 | <u>0.731</u> | 9.72 |
| LogicRAG | 0.490 | 9.94 | <u>0.851</u> | 6.32 | 0.802 | 4.10 | 0.714 | 6.79 |
| Hi-Q | 0.557 | 23.75 | 0.790 | 10.99 | <u>0.841</u> | 7.68 | 0.729 | 14.14 |
| G3RAG | 0.506 | 13.02 | 0.730 | 4.87 | 0.819 | 3.80 | 0.685 | 7.23 |
| LinearRAG | 0.441 | 10.33 | 0.833 | 5.35 | 0.825 | 4.86 | 0.700 | 6.85 |
| HippoRAG 2 | 0.438 | 9.24 | 0.735 | 5.12 | 0.786 | 3.97 | 0.653 | 6.11 |
| HippoRAG | 0.242 | <u>5.84</u> | 0.664 | 4.61 | 0.601 | 3.19 | 0.502 | <u>4.55</u> |
| LightRAG | 0.431 | 8.42 | 0.666 | 6.47 | 0.796 | 6.90 | 0.631 | 7.26 |
| PathRAG | 0.403 | 7.80 | 0.638 | 3.75 | 0.775 | 4.23 | 0.605 | 5.26 |
| MemGraphRAG | 0.384 | 8.81 | 0.645 | 4.49 | 0.753 | 3.33 | 0.594 | 5.54 |
| **DeFT-RAG v2 (ours)** | **0.635** | **2.96** | **0.864** | **2.45** | **0.858** | **1.19** | **0.786** | **2.20** |

DeFT-RAG v2 is the most accurate and the fastest method on all three benchmarks. Against the most accurate baseline on each benchmark, it is 7.6 points more accurate and 5.3x faster on MuSiQue (Self-Ask; significant, exact McNemar p < 0.00001), 1.3 points more accurate and 2.6x faster on 2WikiMultiHopQA (LogicRAG; p = 0.23), and 1.7 points more accurate and 6.5x faster on HotpotQA (Hi-Q; p = 0.13). It is faster because its LLM calls are short (13-45 output tokens per question in total, against 73-2,341 for the baselines) and each step makes one DM request.

Notes on the setup: DeFT-RAG v2, Self-Ask and LogicRAG answered with the model split 4/36 layers over two GPUs; the graph-based methods (RAG + rerank, G3RAG, LinearRAG, HippoRAG 2, MemGraphRAG, LightRAG, PathRAG) with 10/30, which is as fast per call; IRCoT, Hi-Q, no retrieval, vanilla RAG and HippoRAG with 2/38, which adds about 0.1 s per LLM call (1-6% of their time). LightRAG and PathRAG use a 98,304-token context so that none of their prompts is cut; every other method uses 16,384. LinearRAG's and MemGraphRAG's times are their run's total time divided by the number of questions, since they record no time per question.

## Results in the paper (arXiv v1)

These are the results of the paper, obtained with the code of the tag `arxiv-v1`. 1,000 questions per benchmark (the test sets of the LogicRAG release), two backbones, thirteen baselines. **Acc** is LLM-judged accuracy, our main metric: gpt-4o-mini runs are judged by Qwen3.6 and Qwen3.6 runs by gpt-4o-mini, so no model grades its own answers. EM and F1 are computed from the answers as given and understate systems that answer in full sentences, such as LightRAG with gpt-4o-mini. Best in **bold**, second best <u>underlined</u>.

**gpt-4o-mini backbone**

| System | MuSiQue EM | F1 | Acc | 2Wiki EM | F1 | Acc | HotpotQA EM | F1 | Acc | Avg EM | F1 | Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No Retrieval | 0.122 | 0.226 | 0.239 | 0.273 | 0.351 | 0.410 | 0.268 | 0.397 | 0.527 | 0.221 | 0.325 | 0.392 |
| Vanilla RAG | 0.238 | 0.347 | 0.412 | 0.459 | 0.553 | 0.659 | 0.468 | 0.619 | 0.799 | 0.388 | 0.506 | 0.623 |
| LightRAG | 0.000 | 0.087 | 0.305 | 0.000 | 0.150 | 0.505 | 0.000 | 0.190 | 0.696 | 0.000 | 0.142 | 0.502 |
| PathRAG | 0.123 | 0.233 | 0.276 | 0.278 | 0.379 | 0.451 | 0.397 | 0.549 | 0.693 | 0.266 | 0.387 | 0.473 |
| HippoRAG | 0.189 | 0.286 | 0.323 | 0.461 | 0.550 | 0.650 | 0.389 | 0.515 | 0.676 | 0.346 | 0.450 | 0.550 |
| HippoRAG 2 | 0.303 | 0.428 | 0.478 | 0.558 | 0.639 | 0.713 | 0.546 | 0.691 | 0.813 | 0.469 | 0.586 | 0.668 |
| MemGraphRAG | 0.275 | 0.398 | 0.453 | 0.524 | 0.576 | 0.635 | 0.514 | 0.665 | 0.795 | 0.438 | 0.546 | 0.628 |
| G3RAG | 0.327 | 0.450 | 0.503 | 0.542 | 0.611 | 0.682 | 0.563 | 0.711 | 0.830 | 0.477 | 0.590 | 0.672 |
| LinearRAG | 0.243 | 0.375 | 0.439 | 0.450 | 0.611 | 0.786 | 0.439 | 0.625 | 0.822 | 0.377 | 0.537 | 0.682 |
| LogicRAG | 0.333 | 0.459 | 0.495 | 0.586 | 0.694 | 0.772 | 0.559 | 0.688 | 0.798 | 0.493 | 0.614 | 0.688 |
| IRCoT | 0.348 | 0.465 | 0.510 | 0.619 | 0.701 | 0.767 | 0.595 | 0.721 | 0.823 | 0.521 | 0.629 | 0.700 |
| Self-Ask | 0.339 | 0.455 | 0.500 | 0.589 | 0.695 | <u>0.849</u> | 0.451 | 0.596 | 0.783 | 0.460 | 0.582 | 0.711 |
| Hi-Q | <u>0.414</u> | <u>0.549</u> | <u>0.577</u> | <u>0.631</u> | <u>0.720</u> | 0.812 | <u>0.600</u> | <u>0.734</u> | <u>0.840</u> | <u>0.548</u> | <u>0.667</u> | <u>0.743</u> |
| **DeFT-RAG (ours)** | **0.453** | **0.587** | **0.629** | **0.678** | **0.767** | **0.852** | **0.627** | **0.775** | **0.874** | **0.586** | **0.709** | **0.785** |

**Qwen3.6-35B-A3B backbone**

| System | MuSiQue EM | F1 | Acc | 2Wiki EM | F1 | Acc | HotpotQA EM | F1 | Acc | Avg EM | F1 | Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No Retrieval | 0.128 | 0.216 | 0.198 | 0.366 | 0.417 | 0.428 | 0.293 | 0.392 | 0.427 | 0.262 | 0.341 | 0.351 |
| Vanilla RAG | 0.297 | 0.373 | 0.397 | 0.553 | 0.618 | 0.670 | 0.604 | 0.726 | 0.809 | 0.485 | 0.572 | 0.625 |
| LightRAG | 0.270 | 0.385 | 0.459 | 0.367 | 0.493 | 0.688 | 0.400 | 0.598 | 0.816 | 0.346 | 0.492 | 0.654 |
| PathRAG | 0.333 | 0.439 | 0.444 | 0.524 | 0.607 | 0.667 | 0.599 | 0.727 | 0.813 | 0.485 | 0.591 | 0.641 |
| HippoRAG | 0.187 | 0.247 | 0.257 | 0.535 | 0.604 | 0.676 | 0.453 | 0.554 | 0.621 | 0.392 | 0.468 | 0.518 |
| HippoRAG 2 | 0.346 | 0.439 | 0.471 | 0.625 | 0.682 | 0.744 | 0.604 | 0.727 | 0.818 | 0.525 | 0.616 | 0.678 |
| MemGraphRAG | 0.265 | 0.340 | 0.388 | 0.537 | 0.576 | 0.621 | 0.542 | 0.654 | 0.740 | 0.448 | 0.524 | 0.583 |
| G3RAG | 0.411 | 0.501 | 0.534 | 0.622 | 0.679 | 0.725 | 0.633 | 0.752 | 0.839 | 0.555 | 0.644 | 0.699 |
| LinearRAG | 0.353 | 0.437 | 0.475 | 0.671 | 0.758 | 0.830 | 0.606 | 0.746 | 0.857 | 0.543 | 0.647 | 0.721 |
| LogicRAG | 0.391 | 0.503 | 0.529 | <u>0.696</u> | <u>0.779</u> | <u>0.838</u> | 0.620 | 0.745 | 0.830 | 0.569 | 0.675 | 0.732 |
| IRCoT | 0.383 | 0.482 | 0.486 | 0.678 | 0.747 | 0.799 | 0.629 | 0.761 | 0.843 | 0.563 | 0.663 | 0.709 |
| Self-Ask | 0.423 | 0.526 | 0.546 | 0.677 | 0.762 | 0.825 | 0.581 | 0.708 | 0.795 | 0.560 | 0.665 | 0.722 |
| Hi-Q | <u>0.466</u> | <u>0.574</u> | <u>0.583</u> | 0.600 | 0.681 | 0.783 | <u>0.652</u> | <u>0.776</u> | <u>0.864</u> | <u>0.573</u> | <u>0.677</u> | <u>0.743</u> |
| **DeFT-RAG (ours)** | **0.494** | **0.615** | **0.636** | **0.716** | **0.801** | **0.867** | **0.658** | **0.799** | **0.871** | **0.623** | **0.738** | **0.791** |


DeFT-RAG also gives the LLM fewer input tokens per question than any other iterative method (1,569, against 1,926 to 13,928 with gpt-4o-mini). With a QA cache shared across the 1,000 MuSiQue questions, 23.1% of sub-questions are answered from the cache, which reduces LLM calls by 12.9% without lowering accuracy (0.642 with reuse vs. 0.629 without). See the paper for the analyses and ablations.

## Repository layout

```
deftrag/
  loop.py            the method: prompts, decision-model requests, the answering loop (solve)
  retriever.py       dense retrieval (Qwen3-Embedding-4B), exactly as used for the paper
  cache.py           the QA cache (exact match, then nearest stored sub-questions + same-question decision)
  make_questions.py  builds the paper's question files from the LogicRAG release
  run_eval.py        runs DeFT-RAG on a question file; resumable, one JSON line per question
  to_bench.py        converts a run to the grading format
  grade.py           LLM-judged accuracy (the paper's judge prompt and settings)
  em_f1.py           exact match and token F1
dm_serving/          the decision-model server used by v2 (single-pass relevance; CC BY-NC 4.0, see dm_serving/NOTICE)
decision_model/      builds the fine-tuning data of the decision model (training splits only) and fine-tunes the
                     single-pass model (finetune_sp.py, calibrate_sp.py)
serving/             optional vLLM 0.32.0 patch for the warm-up switch (DEFTRAG_SPEED=...,warmup); not needed
assets/              the overview figure
```

All prompts are in `deftrag/loop.py` and are exactly the strings used for the results in the paper (they are also listed in its appendix); v2 changes none of them except that the gate's sufficiency question names `p1` through `p20` instead of `p10`. The prompts call the QA pairs "facts".

## Reproducing the results

### 1. Install

Python 3.10+ and a GPU. One GPU with about 20 GB of free memory runs the decision model; the embedder needs about 8 GB more (it is spread across GPUs if needed); a local Qwen3.6 backbone needs its own GPU memory.

```bash
git clone https://github.com/Dingyi-Kang/DeFT-RAG.git && cd DeFT-RAG
pip install -r requirements.txt
```

### 2. Data

We use the corpora and 1,000-question test sets released with [LogicRAG](https://github.com/chensyCN/LogicRAG) (Chen et al., 2026), the same files as every baseline in the paper.

```bash
git clone https://github.com/chensyCN/LogicRAG.git
export LOGICRAG_DIR=$PWD/LogicRAG
python deftrag/make_questions.py questions      # questions/{musique,2wikimultihopqa,hotpotqa}.json
```

The question files have the same ids, question text, gold answers and order as in the paper. The corpus embeddings are computed on the first run (about 27,600 passages in total) and cached in `emb_cache/` (set `DEFTRAG_EMB_CACHE` to change it).

### 3. The decision model

**v2 (default).** The single-pass decision model is on Hugging Face: [Dingy-Kang/DeFT-RAG-DM-4B-single](https://huggingface.co/Dingy-Kang/DeFT-RAG-DM-4B-single). It is served by `dm_serving/server_fast.py`, which uses the model code of the StartLux-Decision release:

```bash
huggingface-cli download startlux-models/StartLux-Decision-4B --local-dir StartLux-Decision-4B   # the model code
huggingface-cli download Dingy-Kang/DeFT-RAG-DM-4B-single --local-dir DeFT-RAG-DM-4B-single     # our model
pip install -r StartLux-Decision-4B/requirements.txt
STARTLUX_DIR=StartLux-Decision-4B python dm_serving/server_fast.py --model DeFT-RAG-DM-4B-single --layout single \
    --port 8090 --no-images --max-length 16384 --name deftrag-dm &
```

It needs about 12 GB of GPU memory. `--layout single` answers all relevance questions of a request from one prompt; every other decision is asked as before.

**Paper (`arxiv-v1`).** The decision model of the paper is [Dingy-Kang/DeFT-RAG-DM-4B](https://huggingface.co/Dingy-Kang/DeFT-RAG-DM-4B). It is served with the server of the StartLux-Decision release, which comes with the base model:

```bash
huggingface-cli download startlux-models/StartLux-Decision-4B --local-dir StartLux-Decision-4B   # the server code
huggingface-cli download Dingy-Kang/DeFT-RAG-DM-4B --local-dir DeFT-RAG-DM-4B                   # our model
pip install -r StartLux-Decision-4B/requirements.txt
cd StartLux-Decision-4B && python -m startlux_decision.server --model ../DeFT-RAG-DM-4B \
    --port 8090 --no-images --max-length 16384 --name deftrag-dm &
cd ..
```

DeFT-RAG reaches it at `http://localhost:8090/v1/systemone` with the request format it was trained for; these are the defaults, so no setting is needed.

### 4. The backbone LLM

Any OpenAI-compatible chat-completions endpoint, at temperature 0.

```bash
# Qwen3.6-35B-A3B, 4-bit, on vLLM (the v2 results above; two 24 GB GPUs, reasoning off)
VLLM_PP_LAYER_PARTITION=4,36 vllm serve cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit --served-model-name qwen3.6-awq \
    --port 8101 --pipeline-parallel-size 2 --kv-cache-memory-bytes 1610612736 --language-model-only \
    --max-model-len 16384 --max-num-seqs 1 --enable-prefix-caching \
    --default-chat-template-kwargs '{"enable_thinking": false}'
# the decision model and the embedder share GPU 0 with the first 4 layers; set NO_CPU_SPILL=1 so that a run stops
# instead of silently placing part of the embedder on the CPU
export DEFTRAG_LLM=qwen3.6-awq DEFTRAG_LLM_URL=http://localhost:8101/v1/chat/completions

# Qwen3.6-35B-A3B on a local Ollama server (the default)
ollama pull qwen3.6:35b-a3b-q8_0
export DEFTRAG_LLM=qwen3.6:35b-a3b-q8_0 DEFTRAG_LLM_URL=http://localhost:11434/v1/chat/completions

# or gpt-4o-mini
export DEFTRAG_LLM=gpt-4o-mini DEFTRAG_LLM_URL=https://<endpoint>/v1/chat/completions DEFTRAG_LLM_KEY=<key>
```

### 5. Run

```bash
python deftrag/run_eval.py musique         questions/musique.json         runs/musique.jsonl
python deftrag/run_eval.py 2wikimultihopqa questions/2wikimultihopqa.json runs/2wiki.jsonl
python deftrag/run_eval.py hotpotqa        questions/hotpotqa.json        runs/hotpotqa.jsonl
```

This runs v2. For the loop of the paper, set `DEFTRAG_SPEED=""` (and serve the paper's decision model; `git checkout arxiv-v1` gives the exact paper code). Each line of the output holds a question's answer and its full trace (sub-questions, QA pairs, decisions, calls and tokens). Runs are resumable: rerunning the same command skips finished questions. With v2 and the 4-bit Qwen3.6 server above, a question takes 1.2-3.0 seconds on average; with the paper's code and gpt-4o-mini, about 10 seconds (median), most of it in decision-model calls.

### 6. Grade

```bash
python deftrag/to_bench.py runs/musique.jsonl runs/musique_bench.json
python deftrag/em_f1.py runs/musique_bench.json                                   # EM and F1

# Acc. The v2 results are judged by Qwen3.8-27B (4-bit AWQ) on an OpenAI-compatible server; the paper used the other
# backbone as judge: Qwen3.6 (Ollama) for gpt-4o-mini runs ...
python deftrag/grade.py --api ollama --judge qwen3.6:35b-a3b-q8_0 --url http://localhost:11434 \
    runs/musique_bench.json runs/musique_graded.json
# ... and gpt-4o-mini for Qwen3.6 runs
python deftrag/grade.py --api openai --judge gpt-4o-mini --url https://<endpoint>/v1 --key <key> \
    runs/musique_bench.json runs/musique_graded.json
```

`grade.py` sends the same request as for every system in the paper: SimpleQA's grading criteria with the question, gold answer and prediction, temperature 0, top-p 1, seed 42, a 16-token verdict, and Qwen3.6's reasoning turned off.

### 7. QA cache (answer reuse)

All main results are obtained without reuse. To answer the questions in order with one shared cache:

```bash
DEFTRAG_REUSE=1 DEFTRAG_CACHE_DIR=caches/musique python deftrag/run_eval.py musique questions/musique.json runs/musique_reuse.jsonl
```

**Expect small differences.** The gpt-4o-mini API does not return identical outputs on every call even at temperature 0, and GPU kernels can change low-order digits of the embeddings and probabilities, so a rerun can differ from the paper by a few questions.

## Settings

| Setting | v2 (default) | Paper (`DEFTRAG_SPEED=""`) |
|---|---|---|
| Retrieval window *w* (retry and fallback) | 20 (no retry; fallback from the gate's 20) | 10 (20) |
| Step limit *T* | 6 | 6 |
| Relevance: keep if p(yes) ≥ | 0.5 | 0.5 |
| Passages kept when one / none pass | 2 / 5 | 2 / 5 |
| Passages kept at most | 5 | 5 |
| Direct answer: sufficient ≥ | 0.7 | 0.7 |
| Direct answer: estimated lookups ≤ | 2 | 2 |
| Enough facts: p(yes) ≥ | 0.5 | 0.5 |
| Reuse: stored sub-questions compared | 5 | 5 |
| Reuse: same meaning p(yes) ≥ | 0.8 | 0.8 |
| Passage length cap (characters) | 3,000 | 3,000 |

These are the defaults in `deftrag/loop.py`. The rules in `DEFTRAG_FIXES` (see the top of `loop.py`) are on by default and identical for every benchmark and backbone.

## Fine-tuning the decision model

All labels come from the gold annotations of the **training** splits of MuSiQue, 2WikiMultiHopQA and HotpotQA; no test question, test passage or test-corpus paragraph is used.

1. Build the relevance, direct-answer, lookup and enough-facts items (training questions in groups of 1,000, each group's own passages as its corpus, top-10 retrieval with DeFT-RAG's embedder): `decision_model/build_ft_data.py`.
2. Add the 2Wiki sub-question and enough-facts items: `decision_model/build_2wiki_loop.py`.
3. Collect realistic enough-facts states by running DeFT-RAG on training-split questions (`decision_model/make_train_runs.py`, then `deftrag/run_eval.py` with `DEFTRAG_CORPUS` set to the training corpus), and label them: `decision_model/build_realgap.py`.
4. Select the rows (about half of the questions; gold plus three random non-gold relevance targets per request): `decision_model/select_rows.py`.
5. Train with the LoRA scripts of the StartLux-Decision release: 1 epoch from StartLux-Decision-4B, LoRA rank 16, alpha 32, dropout 0.05 on all attention and MLP projections, peak learning rate 1e-4, micro-batches of 8,192 tokens, gradient checkpointing, gradient clipping at 1.0. Then fit one temperature per question type (yes/no, and the lookup estimate) on the training-split development examples.

The final data has 48,036 training and 7,806 development examples (these build the paper's model).

**The v2 single-pass model** starts again from StartLux-Decision-4B, on the same training requests:

6. Give every passage of a request a relevance label instead of a selection (`decision_model/build_all_labels.py`: the full build of steps 1-3 and the selected file of step 4), then the 2Wiki sub-question requests too (`decision_model/build_all_labels_2wiki.py`): 22,655 requests, 61,529 relevance labels, 14.8% of them yes.
7. Train with `decision_model/finetune_sp.py` (set `SP_PKG` to the StartLux-Decision code): the relevance questions of a request become one prompt and the loss is taken at each passage's position; 1 epoch, the LoRA settings above, `--max-tokens 8192 --accum 1 --rel-yes-weight balanced` (yes and no labels carry the same total weight, one weight for the whole file, so the threshold stays 0.5), on two GPUs with `torchrun --nproc_per_node=2`.
8. Fit the temperatures with `decision_model/calibrate_sp.py --rel-weights <run>/rel_weights.json` on `dev_full.jsonl` from step 4. Paths are set with the environment variables at the top of each script (`DEFTRAG_WORK`, `DEFTRAG_DATA`, `LOGICRAG_DIR`). The fine-tuned model is released on Hugging Face (see [Decision model](#3-the-decision-model)), so this step is needed only to rebuild it.

## Citation

```bibtex
@article{kang2026deftrag,
  title   = {{DeFT-RAG}: Decomposing Multi-Hop Questions into Self-Contained Sub-Questions with Reusable Answers},
  author  = {Kang, Dingyi and Li, Bingzhe},
  journal = {arXiv preprint arXiv:2610.37826},
  year    = {2026}
}
```

If you use the decision model, please also cite [StartLux-Decision](https://huggingface.co/startlux-models/StartLux-Decision-4B), from which it is fine-tuned.

## License

The code in this repository is released under the MIT License (see `LICENSE`). The fine-tuned decision model is derived from StartLux-Decision-4B and, like it, is licensed under CC BY-NC 4.0 (research and other non-commercial use only). The LogicRAG data are used under their own license.
