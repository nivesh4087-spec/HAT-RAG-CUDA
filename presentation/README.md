# HAT-RAG technical presentation

HAT-RAG helps answer questions about a set of documents. It first finds passages that could answer the question. It then gives those passages to a language model so the answer can point back to its sources.

```mermaid
flowchart LR
    subgraph Offline [Before anyone asks a question]
        D[Source documents] --> C[Split into short passages]
        C --> E[Turn each passage into numbers]
        E --> T[Group related passages and summarize each group]
        T --> H[Save the tree and links]
    end
    subgraph Online [When someone asks a question]
        U[Question] --> Q[Turn the question into numbers]
        Q --> R[Search the tree and rank passages]
        R --> S[Give the model numbered passages]
        S --> A[Answer with sources]
    end
    H --> R
```

## Presentation order

| Slide | What to explain | Speaker notes |
|---|---|---|
| 1. Problem and design | A full scan checks every passage. A tree lets us start with summaries and explore promising groups. | Walk through what happens before and after someone asks. |
| 2. Input and chunks | Keep whole sentences together and record where each short passage came from. | [Corpus and chunking](01-corpus-and-chunking.md) |
| 3. Inside the encoder | MiniLM reads words and word pieces in context, then represents the whole passage with 384 numbers. | [Dense encoder](02-dense-encoder.md) |
| 4. Building the tree | Spherical k-means groups passages with similar meaning. Each group gets a summary. | [Tree construction](03-tree-construction.md) |
| 5. Linking and saving the tree | **Alpha links** connect related passages or summaries in different branches. Save the tree for future searches. | [Tree construction](03-tree-construction.md#alpha-links-and-persistence) |
| 6. Following a question | Keep the most promising branches, check names like Tesla, and rank the passages we find. | [Query and retrieval](04-query-and-retrieval.md) |
| 7. From evidence to answer | Give the language model the question and numbered passages. Check which passage backs up the answer. | [Generation and demo](05-generation-and-demo.md) |
| 8. Live walkthrough | Show the tree and run the Tesla warranty question. Open the top passage and explain which sentence supports the answer. | [Live walkthrough](05-generation-and-demo.md#live-walkthrough) |
| 9. Results and trade-offs | How much evidence did we find? How many items did we check? How long did it take? Was the final answer right? | [Evaluation](06-evaluation.md) |
| 10. Technical defense | Rehearse the encoder, clustering, graph math, device choices, and limits. | [Technical Q&A](07-technical-qa.md) |

## Opening explanation

> Suppose you ask how Tesla sets aside money for warranty repairs. HAT-RAG finds the part of the report that explains the policy, then gives that part to the answer model. You can open the source and see where the answer came from.

## The five steps to practise aloud

1. **Break up the reports.** A report covers several topics. We save short passages separately, so a question about warranty costs can lead to the relevant few sentences. Each passage keeps its filename and place in the report. [Chunking](01-corpus-and-chunking.md)
2. **Turn the text into numbers.** MiniLM turns each passage into a list of 384 numbers, called an **embedding**. We use the same model on the question. That lets the search compare meaning even when the wording differs. [Dense encoder](02-dense-encoder.md)
3. **Build the tree once.** We group similar passages and give each group a summary. The summary lets the search get an idea of what is inside a group before it opens the passages. [Tree construction](03-tree-construction.md)
4. **Find evidence when the question arrives.** We follow the best-matching summaries, look up the name “Tesla,” and check shortcuts to related passages. In the demo, the search ranked Tesla's warranty passage first. [Query and retrieval](04-query-and-retrieval.md#algorithm-4-in-five-steps)
5. **Write an answer from the evidence.** The answer model gets the question and the numbered passages. The Tesla passage says the company sets up the reserves at vehicle delivery and uses past repair claims and estimates of part failures. We can show that passage when explaining the answer. [Live walkthrough](05-generation-and-demo.md#live-walkthrough)

**One result worth remembering.** On the news test, HAT-RAG compared the question with about 3.6% of the tree on average. Flat search still ran faster on the test CPU because it could check all the passages in one fast calculation. [Evaluation](06-evaluation.md#reported-results-and-the-claim-each-supports)

We built the tree, the search steps, and the tests that measure how well they work. MiniLM is the existing model we use to turn text into numbers. BART can write the group summaries when we build the tree. Groq or Gemini provides the model that writes the final answer. [Algorithm files](../algorithms/README.md)

## Words to explain as you go

| Term | In everyday words |
|---|---|
| Corpus | The collection of documents we search. |
| Chunk or passage | A short piece of a document. |
| Embedding | A list of numbers that lets us compare the meaning of two pieces of text. |
| Index | The saved tree, links, and numbers that make search possible. |
| Leaf, abstract, and root | A leaf holds an original passage. An abstract summarizes a group. The root is the top of the tree. |
| Retrieval | Finding the passages that could answer the question. |
| Citation | A pointer from a claim in the answer to the passage that supports it. |
