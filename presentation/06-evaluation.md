# 6. How the project measures retrieval and answers

## Experiment design

Each retrieval method receives the same corpus, embedding space, query vector, and top-$k$ setting. The finance benchmark uses 52 questions over 24 passages from five summaries. The synthetic benchmark scales from 8 to 512 dossiers with planted facts and cross-document links. The MultiHop-RAG experiment uses 609 news articles and 22,838 passages from a 25,673-node tree. The reported full-corpus comparison below uses 1,789 held-out test questions, with routing settings selected on the development split. The large-corpus harness filters to questions whose labelled evidence can be found in the indexed leaves. [Experiment protocol](../algorithms/compare-algos/README.md) · [MultiHop-RAG dataset paper](https://arxiv.org/abs/2401.15391)

## Metrics and how to read them

| Metric | What is measured |
|---|---|
| Evidence recall at $k$ | For each question, the fraction of labelled evidence items covered by the top $k$. Reported scores average across questions. |
| Hit at $k$ | Whether the question has at least one labelled evidence item in the top $k$. |
| All evidence at $k$ | Whether the top $k$ cover every labelled evidence item for the question. |
| MRR | Mean reciprocal rank of the first result that covers a labelled evidence item. A miss gives zero. |
| Document coverage and precision | Whether the returned nodes represent gold source documents. These document-level measures can give credit independently of fact-level evidence recall. |
| Nodes scored | Number of embeddings compared against the question. A HAT count can include internal nodes as well as leaves. |
| Retrieval latency | Time for search with a prepared query vector. The harness warms the retriever, takes a median of repeated search timings per question, and summarizes across questions. Encoder load, query encoding, and API generation are measured separately. |

For example, suppose a question needs two evidence items. If one appears at rank 2 and the other is absent from the first five results, recall at 5 is $1/2$, hit at 5 is 1, all evidence at 5 is 0, and reciprocal rank is $1/2$. The scorer requires matching provenance plus sufficient text overlap. A key-term item needs at least 60% of its terms, rounded up. An evidence-sentence item uses at least 50% of its normalized word trigrams. An abstract earns fact-level credit based on its own text and matching provenance. [Scoring implementation](../algorithms/compare-algos/run_comparison.py)

## Reported results and the claim each supports

| Corpus | HAT-RAG recall@5 | Flat dense | RAPTOR-style collapsed | Graph PPR | HAT-RAG nodes scored |
|---|---:|---:|---:|---:|---:|
| Finance, 24 passages | 85.0% | 83.9% | 74.6% | 83.4% | 23.9 |
| Synthetic, 1,582 passages | 96.2% | 77.4% | 75.0% | 88.9% | 154 |
| Synthetic, 6,332 passages | 97.6% | 50.8% | 49.7% | 88.3% | 199 |
| MultiHop-RAG, 22,838 passages | 20.5% | 20.9% | 19.9% | 23.7% | 936 |

- **Small finance corpus.** HAT scores almost as many vectors as there are leaves. This is a readable corpus for explaining the algorithm and tracing evidence. [Finance results](../algorithms/compare-algos/results/tables.md#finance-corpus-all-metrics-52-queries-k--5)
- **Synthetic scaling.** When the passages grew about fourfold from 1,582 to 6,332, HAT's scored nodes went from 154 to 199 while maintaining high evidence recall. The synthetic corpus contains named projects and controlled distractors. On the 64-document ablation, removing entity linking moved recall@5 from 97.2% to 72.9%. [Scaling and ablations](../algorithms/compare-algos/README.md)
- **Real news.** HAT scored 936 of 25,673 tree nodes on average, or 3.6%. Flat scored all 22,838 leaves and had similar recall. Graph PPR found more evidence. Flat search took about 2.6 ms and HAT about 67.7 ms in the reported CPU setup. A contiguous matrix–vector multiply can beat the dynamic graph and beam work in elapsed time even with many more vector comparisons. [MultiHop results](../algorithms/compare-algos/README.md#c-multihop-rag-22838-real-passages)
- **Cost and accuracy move together.** A dev-selected capped configuration scored 262 nodes on the MultiHop test split and recorded 19.8% recall at 5. The full setting scored 936 nodes at 20.5%. The beam and the entity posting cap are explicit controls for this trade-off. [MultiHop ablations](../algorithms/compare-algos/README.md)

Balanced routing gives an intuition for lower candidate growth. The experiments establish observed scaling for these corpora and settings. Approximate nearest-neighbor indexes are a separate comparison from the exact flat baseline used here. [Benchmark limitations](../algorithms/compare-algos/README.md#limitations)

## Answer evaluation

The separate answer benchmark uses 45 held-out MultiHop questions, five retrieved results per question, the same `openai/gpt-oss-120b` model across retrievers, and a short-answer prompt. Its heuristic normalizes text and checks for the gold answer, with a special rule for yes/no. It measures answer agreement under that scorer. A citation-grounding audit would additionally check whether each claim is supported by the attributed passage.

| Retrieval used for the prompt | Reported answer accuracy |
|---|---:|
| HAT-RAG | 35.6% |
| Flat dense | 44.4% |
| RAPTOR-style collapsed | 35.6% |
| Graph PPR | 46.7% |

The sample is small, and the report gives roughly ±14 percentage points of uncertainty. A missing evidence item can cause an incomplete or wrong response. Generation can also fail when the correct evidence is present. Use retrieval recall and answer accuracy separately when discussing the pipeline. [Answer scorer](../algorithms/compare-algos/run_answer_eval.py) · [Answer benchmark report](../algorithms/compare-algos/README.md#d-end-to-end-answers)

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
