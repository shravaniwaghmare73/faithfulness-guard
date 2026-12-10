# faithfulness-guard

Catching hallucinations in RAG answers before they reach a user. The guard checks every sentence of an answer against the source material it was written from, flags what the sources do not support, and comes with a measured trade-off:
- how many hallucinated sentences it catches;
- how many good sentences it wrongly flags;
- an adjustable threshold with a **statistical recall guarantee**.

It is evaluated on **RAGTruth** (Niu et al., ACL 2024). The dataset has responses from six LLMs to question-answering, news-summarisation and data-to-text tasks, and human annotators marked the exact spans that conflict with, or are not backed by, the provided context.

## How it works

```
answer ──► sentences (with character offsets)
                 │
context ──► overlapping windows of whole sentences (≤ 80 words)
                 │
   for each sentence: BM25 picks the 3 most related windows
                 │
   NLI cross-encoder (DeBERTa-v3): P(entailment), P(contradiction) for each window
                 │
   unsupported = 1 − max entailment      response score = its worst sentence
                 │
   threshold from calibration data ──► annotate | redact | abstain
```

**Why windows.** NLI models read about 400 tokens, and RAGTruth contexts run to 10,000 characters. Feeding the whole context means the evidence for a late sentence is often cut off. Retrieving the right windows first keeps each check inside the model's input. The `full` method is that shortcut, kept as a baseline.

**Questions.** For question answering, the question is prepended to the evidence, so a short answer like "Yes, it is" can still be checked.

## Evaluation

| | |
|---|---|
| Test | 450 responses from RAGTruth's test split, stratified by task and label (449 after dropping one with no sentences): 158 contain a hallucination, as do 269 of their 3,267 sentences |
| Calibration | 300 responses from the training split (quality "good"), with 246 hallucinated sentences. Every threshold comes from here and never from the test set |
| Labels | a sentence is hallucinated if it overlaps an annotated span; a response is hallucinated if it has any span |

**Detectors compared:**
- `lexical`: the share of content words missing from the context; no model.
- `full-small`, `full-base`: NLI against the whole (truncated) context.
- `windowed-small`, `windowed-base`: NLI against BM25-retrieved windows.
- Optionally, an **LLM judge**: Gemini marks unsupported sentences (`fguard judge`). It is compared on the same responses, but was not part of the run reported below.

The NLI models are [`cross-encoder/nli-deberta-v3-small`](https://huggingface.co/cross-encoder/nli-deberta-v3-small) and [`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli). Neither was trained on RAGTruth.

**Metrics:**
- Response- and sentence-level AUROC (with bootstrap 95% CI) and AUPRC.
- F1 at the threshold that maximised F1 on calibration data.
- A breakdown by task.

**Recall guarantee (split conformal).** Take the scores of the n hallucinated calibration sentences. Flag every sentence scoring at least the ⌊α(n+1)⌋-th smallest of them. A new hallucinated sentence is then missed with probability at most α, assuming calibration and deployment sentences are exchangeable. The report checks this on the test set and shows the cost: the false-alarm rate on supported sentences at each recall level.

### Results

![detection results](docs/detection.png)

| Detector | Response AUROC [95% CI] | Response AUPRC | Sentence AUROC [95% CI] | Sentence F1 | ms / response (Mac CPU) |
|---|---|---|---|---|---|
| lexical (no model) | 0.748 [0.701, 0.791] | 0.541 | 0.729 [0.704, 0.755] | 0.243 | 0.3 |
| full-small | 0.666 [0.618, 0.716] | 0.457 | 0.523 [0.485, 0.559] | 0.156 | 504 |
| full-base | 0.752 [0.707, 0.797] | 0.545 | 0.649 [0.619, 0.678] | 0.201 | 1,107 |
| windowed-small | 0.653 [0.601, 0.704] | 0.431 | 0.669 [0.636, 0.703] | 0.211 | 603 |
| **windowed-base** | **0.751** [0.706, 0.796] | **0.564** | **0.772** [0.747, 0.798] | **0.270** | 1,055 |

Response-level AUROC by task (in brackets: hallucinated answers out of the total):

| Detector | Data2txt (97/151) | QA (27/147) | Summary (34/151) |
|---|---|---|---|
| lexical | 0.620 | 0.719 | 0.692 |
| full-base | 0.494 | 0.665 | 0.678 |
| windowed-base | 0.592 | **0.760** | **0.826** |

Recall guarantee for `windowed-base` at sentence level (thresholds set on calibration responses, checked on test):

| Target recall | Recall achieved on test | False alarms on supported sentences | Precision |
|---|---|---|---|
| 95% | 97.0% | 70.6% | 0.11 |
| 90% | 92.2% | 59.7% | 0.12 |
| 80% | 84.4% | 43.0% | 0.15 |
| 70% | 74.0% | 34.9% | 0.16 |

What the run shows:
- **Windowing is what makes NLI work at sentence level.** With the base model, checking each sentence against retrieved windows instead of the truncated whole context raises sentence AUROC from 0.649 to 0.772. The small model gains the same way (0.523 to 0.669). On summaries, the long-context task, response AUROC goes from 0.678 to 0.826.
- **A simple baseline is hard to beat on whole answers.** The share of content words missing from the sources scores 0.748 at response level, statistically level with both base-model detectors. Hallucinations in RAGTruth often introduce names and numbers the sources never mention, which word overlap catches. Windowed NLI pulls ahead where wording differs from the source: per sentence (0.772 against 0.729), and on QA and summaries.
- **The recall guarantee held.** For every target, the windowed detector caught at least the promised share of hallucinated test sentences. The table also shows the cost: only about 8% of sentences are hallucinated, so catching 90% of them means flagging about 60% of supported sentences too. At this accuracy, the guarantee suits a "highlight for review" workflow, not automatic deletion.
- **Data-to-text is the weak spot for every detector** (AUROC 0.45–0.62). Its sources are JSON-like business records rather than prose, which NLI models were not trained on, and two-thirds of its answers contain a hallucination.
- **The small NLI model is not enough.** At both levels it is no better, or worse, than the word-overlap baseline.

NLI scores were computed on a MacBook CPU; on a GPU (`notebooks/eval_colab.ipynb`) the same run takes minutes.

## Use it

The quickest way to reproduce the evaluation is [`notebooks/eval_colab.ipynb`](notebooks/eval_colab.ipynb) on a free Colab T4: Run all, about 10 minutes.

Locally:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q
fguard eval-all            # all five detectors on 300 calibration + 450 test responses -> results/*.json (NLI scores are cached)
fguard report              # -> results/summary.md, docs/detection.png
fguard judge --limit 100   # optional: needs GEMINI_API_KEY in .env, 100 requests
```

Guard one answer from the command line, with the windowed-base threshold set for 90% recall:

```bash
fguard check --context source.txt --answer "The plant opened in 1998. It employs 4,000 people." --alpha 0.1 --policy annotate
```

Or from Python:

```python
from fguard.guard import Guard

guard = Guard.from_results("results/windowed-base.json", alpha=0.1, policy="redact")
report = guard.check(context=sources, answer=llm_answer, question=user_question)
report["verdict"]            # "supported" / "unsupported"
report["sentences"]          # per sentence: unsupported score, flagged, the evidence window it was checked against
report["output"]             # answer with unsupported sentences annotated, removed, or replaced by an abstention
```

## Layout

```
src/fguard/
  text.py       sentence splitting with offsets, evidence windows, BM25, lexical baseline
  data.py       RAGTruth loading, span -> sentence labels, stratified sampling
  nli.py        NLI cross-encoders with label mapping, batching and an SQLite score cache
  detect.py     windowed / full / lexical detectors
  metrics.py    AUROC, AUPRC, F1 thresholds, conformal recall threshold, bootstrap
  evaluate.py   calibration + test evaluation
  judge.py      Gemini judge baseline (cached, paced, resumable)
  guard.py      the guard as a library: annotate, redact or abstain
  report.py     tables and plots
  cli.py        fguard command
```

## Limitations

- **Sentence granularity.** A sentence counts as hallucinated if any part of it is, so a long sentence with one wrong number is flagged as a whole. The guard redacts sentences, not phrases.
- **Pronouns.** A sentence like "It closed in 2003" is checked without the sentence before it. This is a known weak point of sentence-level NLI.
- **Exchangeability.** The recall guarantee holds only when deployment answers look like the calibration answers: similar tasks, similar generators. A new domain needs a new calibration set, a few hundred annotated responses.
- **Data-to-text.** The structured-data contexts are JSON-like rather than prose, which NLI models were not trained on.

## Data and licence

RAGTruth (Niu et al., 2024, MIT licence), via [`wandb/RAGTruth-processed`](https://huggingface.co/datasets/wandb/RAGTruth-processed), downloaded at run time. Code: MIT.
