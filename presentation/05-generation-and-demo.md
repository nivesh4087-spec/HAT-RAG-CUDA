# 5. From ranked passages to an answer

> Search finds Tesla's warranty passage. The answer model gets the question and that passage marked `[1]`. If it says Tesla sets up reserves when the vehicle is delivered, we can open source `[1]` and check that the report actually says that.

## The generation path

1. **Number the passages.** `build_sources()` looks up the original text for each search result. It gives the results numbers in ranked order and adds the document title and passage number when available. The default source budget is 1,800 words, so the last passage may be shortened or left out.
2. **Prepare the request.** `build_messages()` puts together the question, the numbered sources, instructions for the model, and recent chat messages if needed. In **grounded mode**, the instructions ask the model to use those sources, cite them with numbers like `[1]`, and say when the passages give too little information. **Open mode** lets the model use general knowledge if it marks it as such.
3. **Send the request.** After the project finds the passages, `LLMClient` sends the messages to Groq or Gemini. `GROQ_API_KEY` or `GEMINI_API_KEY` gives access to the service. `GROQ_MODEL` or `GEMINI_MODEL` can select the model. The answer benchmark uses short-answer instructions.
4. **Show the answer with its sources.** The code checks whether a citation number points to a passage we sent. In the source panel, check whether that passage actually supports the claim. [Generation code](../algorithms/llm_answer.py) · [Streamlit answer and source display](../app.py)

### Three different roles for models

| Model or component | Stage | Output |
|---|---|---|
| MiniLM sentence encoder | Building the tree and asking a question | The numbers used to compare passages, summaries, and questions |
| BART in `llm` build mode | Building the tree | A summary of a group of passages |
| Chat model via Groq or Gemini | After the search | The final answer |

A group summary helps point the search in the right direction. The default HAT search sends original passages as evidence for the answer. The collapsed search can also return summaries, which are labelled as such. [Summarizer](../algorithms/algo3_hierarchical_abstract_tree.py) · [Retrieval](04-query-and-retrieval.md)

## Live walkthrough

From the repository root with the dependencies installed, use the standalone Studio for the tree and retrieval portion of the presentation.

```powershell
python web_server.py
```

1. Open [HAT-RAG Studio](http://127.0.0.1:8000/) and select the Tier 1 finance tree. Open an original passage and a group summary. Turn on lateral links to show where the search can jump between branches.
2. In **Interactive Search**, ask **How does Tesla set its warranty reserves?** These are amounts the company sets aside for expected warranty costs. Choose HAT-RAG, `k = 5`, and beam width `3`. Show the list of passages and the **trace**, which records how the search found them. Studio gets the results from `POST /api/search`. [Studio HTML](../web/index.html) · [Search endpoint](../web_server.py)
3. Open the first Tesla passage. It says Tesla sets up the reserves when a vehicle is delivered. Tesla uses past repair claims and estimates of how parts might fail. Show the report filename and passage number so the examiner can see where that answer came from. [Source report](../finance_data/reports/TSLA_Tesla_Financial_Report_2024.txt)
4. For a written answer, run the command below with an API key, or go to **Ask** in Streamlit. Open the cited passage and compare it with the answer. [CLI](../algorithms/llm_answer.py) · [Streamlit app](../app.py)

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
| Five abstracts competed for a beam of three | At that step, we had five summaries to choose from. We kept the three with the best scores. |
| `tesla` matched five leaves and added one | The search already had four of the five passages. Looking up the name found the last one. |
| Two additional leaves arrived through alpha links | Shortcuts to other groups added two passages to the list. |
| PageRank ran on 16 leaves and the search scored 21 nodes | It compared the question with 16 passages and five summaries, then used PageRank to order the passages. |
| `TSLA#c4` ranked first | This passage explains the warranty policy. The CLI shows the top ranking score as `1.000`. |

The trace above was reproduced using the CPU CLI with MiniLM. Studio timings and counts can vary with the settings. If the answer API is unavailable, you can still show the question, first result, and source text in Studio.

**A short answer you can say aloud.** “Tesla sets up the warranty reserves when it delivers a vehicle. It estimates how much to set aside using past repair claims and predictions about which parts might fail [1].” Source `[1]` points to the first passage sent to the answer model. This wording is an example based on that passage. [Source report](../finance_data/reports/TSLA_Tesla_Financial_Report_2024.txt)

## Showing a direct API comparison

For an optional experiment, ask the same model the same question three ways. Give it the question alone, give it every document, or give it only the passages HAT-RAG finds. Include one question you can answer from the reports and one about a detail the reports leave out. Check every answer against the original text. This shows what changes when the model is given evidence and when that evidence has already been narrowed down. [Answer benchmark and scoring](06-evaluation.md#answer-evaluation)
