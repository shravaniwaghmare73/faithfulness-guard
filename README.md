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
| Test | 900 responses from RAGTruth's test split, stratified by task and label |
| Calibration | 600 responses from the training split (quality "good"). Every threshold comes from here and never from the test set |
| Labels | a sentence is hallucinated if it overlaps an annotated span; a response is hallucinated if it has any span |

**Detectors compared:**
- `lexical`: the share of content words missing from the context; no model.
- `full-small`, `full-base`: NLI against the whole (truncated) context.
- `windowed-small`, `windowed-base`: NLI against BM25-retrieved windows.
- Optionally, an **LLM judge**: Gemini marks unsupported sentences, run on 100 of the test responses and compared on the same responses.

The NLI models are [`cross-encoder/nli-deberta-v3-small`](https://huggingface.co/cross-encoder/nli-deberta-v3-small) and [`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli). Neither was trained on RAGTruth.

**Metrics:**
- Response- and sentence-level AUROC (with bootstrap 95% CI) and AUPRC.
- F1 at the threshold that maximised F1 on calibration data.
- A breakdown by task.

**Recall guarantee (split conformal).** Take the scores of the n hallucinated calibration sentences. Flag every sentence scoring at least the ⌊α(n+1)⌋-th smallest of them. A new hallucinated sentence is then missed with probability at most α, assuming calibration and deployment sentences are exchangeable. The report checks this on the test set and shows the cost: the false-alarm rate on supported sentences at each recall level.

### Results

<!-- results go here after the evaluation run -->

## Use it

The quickest way to reproduce the evaluation is [`notebooks/eval_colab.ipynb`](notebooks/eval_colab.ipynb) on a free Colab T4: Run all, about 10 minutes.

Locally:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q
fguard eval-all            # all five detectors -> results/*.json (NLI scores are cached, so re-runs are instant)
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
