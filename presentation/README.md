# HAT-RAG technical presentation

HAT-RAG builds a hierarchical abstract tree over a document collection. It searches the tree and a graph of related passages for evidence, then passes that evidence to a language model for a cited answer. The project evaluates the retrieval stage separately from the answer stage.

```mermaid
flowchart LR
    subgraph Offline [Offline index construction]
        D[Source documents] --> C[Sentence-window chunks]
        C --> E[MiniLM leaf embeddings]
        E --> T[Spherical k-means and parent abstracts]
        T --> H[Persisted tree and alpha links]
    end
    subgraph Online [Online question answering]
        U[Question] --> Q[Same MiniLM encoder]
        Q --> R[Beam routing and candidate graph ranking]
        R --> S[Numbered evidence]
        S --> A[Cited answer]
    end
    H --> R
```

## Presentation order

| Slide | What to explain | Speaker notes |
|---|---|---|
| 1. Problem and design | Full scans compare against every passage. The tree gives a search route through groups of related passages. | Explain the offline and online paths in the diagram. |
| 2. Input and chunks | A sentence window preserves complete sentences, section metadata, and source IDs. | [Corpus and chunking](01-corpus-and-chunking.md) |
| 3. Inside the encoder | BERT WordPiece → six MiniLM Transformer layers → masked mean pooling → 384-dimensional unit vector. | [Dense encoder](02-dense-encoder.md) |
| 4. Building the hierarchy | Spherical k-means groups directions. A representative abstract is written and embedded for each cluster. | [Tree construction](03-tree-construction.md) |
| 5. Linking and saving the tree | Alpha links connect similar nodes under different parents. JSON stores the hierarchy and vector provenance. | [Tree construction](03-tree-construction.md#alpha-links-and-persistence) |
| 6. Following a question | Encode once. Descend with a beam, add entity matches, expand leaf neighbors, and rank the candidate graph. | [Query and retrieval](04-query-and-retrieval.md) |
| 7. From evidence to answer | Assemble numbered passages and submit them with the question to the generation API. Inspect the citations against the original text. | [Generation and demo](05-generation-and-demo.md) |
| 8. Live walkthrough | Show the tree and run the Tesla warranty question. Open the top passage and explain which sentence supports the answer. | [Live walkthrough](05-generation-and-demo.md#live-walkthrough) |
| 9. Results and trade-offs | Report evidence recall, nodes scored, latency, and answer accuracy as distinct measurements. | [Evaluation](06-evaluation.md) |
| 10. Technical defense | Rehearse the encoder, clustering, graph math, device choices, and limits. | [Technical Q&A](07-technical-qa.md) |

## Opening explanation

> We turn each document into passages and encode those passages using the pretrained MiniLM sentence model. The builder clusters their directions, writes an abstract for each cluster, and repeats the process up the tree. At query time, the same encoder embeds the question. A bounded beam chooses promising branches, and a graph walk ranks the candidate passages using related evidence. The answer model then receives the selected text with citations. Our benchmarks measure both the evidence we find and how much of the index we score.

The project contribution is in the index design, retrieval workflow, and evaluation. MiniLM supplies pretrained embeddings. The configured BART checkpoint can write offline abstracts. Groq or Gemini supplies the online answer model. These components have separate inputs, outputs, and runtime costs. [Algorithm files](../algorithms/README.md)
