# 6. How the project measures retrieval and answers

> We ask two things. Did the search find the right evidence? Did the answer model use it to give the right answer? We also count how many items the search checked and time how long it took.

## Experiment design

Every method gets the same documents, embeddings, and question. Each returns up to the same number of items, called **top-$k$**. We compare them on three sets. The finance set has 52 questions and 24 passages. The synthetic set has between 8 and 512 made-up reports with known facts. MultiHop-RAG uses 609 news articles split into 22,838 passages. Its tree has 25,673 items including summaries.

For the reported news comparison, we picked search settings on a separate practice set and measured results on 1,789 **held-out** questions. Those are questions saved for the final test. The test runner checks that the expected evidence exists in the passages being searched. [Experiment protocol](../algorithms/compare-algos/README.md) · [MultiHop-RAG dataset paper](https://arxiv.org/abs/2401.15391)

## Metrics and how to read them

| Metric | What is measured |
|---|---|
| Evidence recall at $k$ | How much of the expected evidence did we find in the first $k$ results? We average the fraction found across questions. |
| Hit at $k$ | Did we find at least one piece of expected evidence? |
| All evidence at $k$ | Did we find every piece of expected evidence? |
| MRR | How far up does the first useful result appear? First place gives 1 point, second gives $1/2$, and no match gives 0. **Mean reciprocal rank** is the average of those scores. |
| Document coverage and precision | Did the results come from the expected reports? This checks which reports we found. Evidence recall checks which facts we found. |
| Nodes scored | How many embeddings did we compare with the question? HAT can score both passages and summaries. |
| Retrieval latency | How long did the search take once the question had been encoded? The test runner warms up the search, repeats it, and uses the middle time for each question. Model loading, encoding, and the answer API call are timed separately. |

**Example.** Suppose we ask when Tesla sets up its warranty reserves and how it estimates the amount. In this example, the second result says *when*, and none of the first five say *how*. The search found one of the two facts, so **recall at 5 is 50%**. It gets a hit for finding something useful, and its reciprocal rank is $1/2$ because the first useful result was second. Finding five passages from Tesla's report would still leave half the question unanswered if those passages only explained *when*.

**If asked how the test decides what counts.** The result must match the expected source and include enough of the expected text. For an item labelled with keywords, at least 60% of the terms must match, rounded up. For a full evidence sentence, at least 50% of its cleaned groups of three consecutive words, called **trigrams**, must match. A summary gets fact credit from its own text and source information. [Scoring implementation](../algorithms/compare-algos/run_comparison.py)

## Reported results and the claim each supports

| Corpus | HAT-RAG recall@5 | Flat dense | RAPTOR-style collapsed | Graph PPR | HAT-RAG nodes scored |
|---|---:|---:|---:|---:|---:|
| Finance, 24 passages | 85.0% | 83.9% | 74.6% | 83.4% | 23.9 |
| Synthetic, 1,582 passages | 96.2% | 77.4% | 75.0% | 88.9% | 154 |
| Synthetic, 6,332 passages | 97.6% | 50.8% | 49.7% | 88.3% | 199 |
| MultiHop-RAG, 22,838 passages | 20.5% | 20.9% | 19.9% | 23.7% | 936 |

- **Small finance set.** HAT scores about as many items as there are original passages. This is the easiest set to use when showing where an answer comes from. [Finance results](../algorithms/compare-algos/results/tables.md#finance-corpus-all-metrics-52-queries-k--5)
- **Made-up reports.** The number of passages grew about fourfold, from 1,582 to 6,332. HAT checked 154 items in the smaller set and 199 in the larger one, with high recall in both. In a separate 64-document test, turning off the name lookup dropped recall@5 from 97.2% to 72.9%. Turning off one feature to see its effect is called an **ablation**. [Scaling and ablations](../algorithms/compare-algos/README.md)
- **Real news.** HAT checked about 936 of 25,673 tree items per question, or 3.6%. Flat search checked all 22,838 original passages and found a similar amount of evidence. Graph PPR found more evidence. **What to say aloud:** “We checked fewer items, but our search took longer on this CPU. Flat search checked everything in about 2.6 milliseconds. Choosing branches and following links took our search about 67.7 milliseconds.” [MultiHop results](../algorithms/compare-algos/README.md#c-multihop-rag-22838-real-passages)
- **The trade-off.** With tighter search limits chosen on the practice set, HAT checked 262 items per question at 19.8% recall@5. The full setting checked 936 at 20.5%. Beam width and the limit on name matches let us adjust how much the search checks. [MultiHop ablations](../algorithms/compare-algos/README.md)

The results describe these document sets and settings. The flat method here checks every passage. An **approximate nearest-neighbor index**, which tries to find similar vectors without checking every passage, would be a different comparison. [Benchmark limitations](../algorithms/compare-algos/README.md#limitations)

## Answer evaluation

To test final answers, we used 45 held-out news questions, five search results per question, and the same `openai/gpt-oss-120b` model for every method. The scoring code cleans up the text and checks whether the expected short answer appears, with a special rule for yes-or-no questions. Checking whether a cited passage actually supports each claim would be a separate test.

| Retrieval used for the prompt | Reported answer accuracy |
|---|---:|
| HAT-RAG | 35.6% |
| Flat dense | 44.4% |
| RAPTOR-style collapsed | 35.6% |
| Graph PPR | 46.7% |

The sample is small, and the report gives roughly ±14 percentage points of uncertainty. The search can miss a needed passage, and the model can answer wrongly even with the right passage. That's why the presentation gives separate results for finding evidence and giving the right answer. [Answer scorer](../algorithms/compare-algos/run_answer_eval.py) · [Answer benchmark report](../algorithms/compare-algos/README.md#d-end-to-end-answers)

## Reproduce the experiments

```powershell
python algorithms/compare-algos/run_comparison.py --sizes 8 16 32 64 128 256 512
python algorithms/compare-algos/run_multihop.py --build-only
python algorithms/compare-algos/tune_multihop_dev.py
python algorithms/compare-algos/run_multihop.py
python algorithms/compare-algos/run_answer_eval.py --provider groq --model openai/gpt-oss-120b --per-type 15 -k 5
python -m pytest -q tests
```

The first full MultiHop build needs the dataset and may take time. The answer run needs provider access. Use the saved [results tables](../algorithms/compare-algos/results/tables.md) in a review. Studio supplies live timings and retrieval traces, and some recall badges in its compare endpoint are preset display figures. [Benchmark commands](../algorithms/compare-algos/README.md#reproduce) · [Studio comparison endpoint](../web_server.py)
