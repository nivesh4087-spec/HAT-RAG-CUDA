# 5. From ranked passages to an answer

## The generation path

1. **Package evidence.** `build_sources()` takes the ranked node IDs and scores, resolves them back to source text, and numbers the results in retrieval order. It adds a document title and passage number when available. Its default budget is 1,800 whitespace words across the source passages. If the last source would exceed the budget, it can be shortened or omitted.
2. **Build the API messages.** `build_messages()` combines a system prompt, optional recent chat turns, numbered sources, and the question. The grounded mode instructs the model to use the supplied sources, cite numbers such as `[1]`, and say when the sources are insufficient. The open mode permits marked general knowledge. The answer benchmark uses a short-answer prompt.
3. **Call the generation model.** `LLMClient` submits chat completions to the selected Groq or Gemini endpoint. `GROQ_API_KEY` or `GEMINI_API_KEY` authorizes the call. `GROQ_MODEL` or `GEMINI_MODEL` can pin the model. Query encoding and evidence retrieval happen in the project before this remote request.
4. **Render the answer and evidence.** The code normalizes citation markers and recognizes source numbers within the supplied range. The source panel exposes evidence for checking support. Citation recognition checks numbering. A reviewer still checks that each cited passage entails the corresponding claim. [Generation code](../algorithms/llm_answer.py) · [Streamlit answer and source display](../app.py)

### Three different roles for models

| Model or component | Stage | Output |
|---|---|---|
| MiniLM sentence encoder | Build and query | An embedding for a chunk, abstract, or question |
| BART, when abstractive build mode is selected | Build | An internal node's routing abstract |
| Groq or Gemini chat model | Query, after retrieval | A response to the user's question |

The routing abstract can omit details. HAT's default passage search returns original leaves as the evidence for generation. Collapsed search can return an abstract among its results, which is labelled accordingly by the source builder. [Summarizer](../algorithms/algo3_hierarchical_abstract_tree.py) · [Retrieval](04-query-and-retrieval.md)

## Live walkthrough

From the repository root with the dependencies installed, use the standalone Studio for the tree and retrieval portion of the presentation.

```powershell
python web_server.py
```

1. Open [HAT-RAG Studio](http://127.0.0.1:8000/). Select the Tier 1 finance tree. In the tree view, open a leaf and an abstract and point out the difference in provenance and content. Enable the lateral links to show how related branches can be connected.
2. In **Interactive Search**, enter **How does Tesla set its warranty reserves?** Select HAT-RAG, `k = 5`, and beam width `3`. Point out the ranked passages, trace, and assembled context. The Studio serves these retrieval payloads through `POST /api/search`. [Studio HTML](../web/index.html) · [Search endpoint](../web_server.py)
3. Open the first Tesla passage. Show the line about establishing warranty reserves at vehicle delivery, using historical repair claims and component failure modeling. The source carries the Tesla report filename and passage index. [Source report](../finance_data/reports/TSLA_Tesla_Financial_Report_2024.txt)
4. For a generated answer, run the separate generation CLI with a configured provider key, or open **Ask** in the Streamlit app. Click the cited source and check the claim against its text. [CLI](../algorithms/llm_answer.py) · [Streamlit app](../app.py)

```powershell
# Retrieval trace and evidence. Uses the shipped finance index and local encoder.
python algorithms/retrieval1_hat_beam_traversal.py --device cpu --beam 3 -k 5 --context --query "How does Tesla set its warranty reserves?"

# Answer generation, using the same saved finance index and the configured provider.
python algorithms/llm_answer.py --provider groq -k 5 --query "How does Tesla set its warranty reserves?"
```

### Verified CLI trace on the shipped finance tree

| Observation | What it means |
|---|---|
| 24 leaves and 32 total nodes | The index includes both passages and abstracts. |
| Five abstracts competed for a beam of three | A routing decision kept the highest-scoring abstracts at that step. |
| `tesla` matched five leaves and added one | Four of those leaves had already been reached. The posting list recovered the remaining one. |
| Two additional leaves arrived through alpha links | Cross-branch neighbors grew the candidate pool. |
| PageRank ran on 16 leaves and the search scored 21 nodes | The 21 scored nodes include the 16 leaves plus five abstracts. |
| `TSLA#c4` ranked first | Its original text supplies the warranty policy. The CLI normalized its rank to `1.000`. |

The trace above was reproduced using the CPU CLI with MiniLM. Studio timings and candidate counts can vary with the selected settings. The demonstration stops at evidence if provider access is unavailable. A source-grounded example answer for the walkthrough is **Tesla establishes warranty reserves at vehicle delivery based on historical repair claims and component failure modeling [1].** [Source report](../finance_data/reports/TSLA_Tesla_Financial_Report_2024.txt)

## Showing a direct API comparison

For an additional experiment, compare three inputs under the same model and question. A question-only request tests what the model supplies from its own knowledge. A full-corpus request tests whether it can find the fact in all the text. A HAT-RAG request tests whether a small retrieved context supplies enough evidence. Use questions with known answers and questions whose requested fact is absent from the corpus, and check each response against that corpus. This separates the effect of providing evidence from the effect of retrieval. [Committed answer benchmark and scoring](06-evaluation.md#answer-evaluation)
