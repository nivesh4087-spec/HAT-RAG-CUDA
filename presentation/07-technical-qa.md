# 7. Technical review questions

Use the short answer first. Open the linked notes for equations, implementation details, or a live example.

## Encoder and input representation

**What algorithm actually runs inside the dense encoder?** An uncased BERT WordPiece tokenizer supplies token IDs and masks to a six-layer MiniLM encoder. The encoder uses 12-head bidirectional self-attention, residual connections, normalization, and GELU feed-forward layers. Masked mean pooling turns the final token matrix into a single 384-dimensional vector, followed by L2 normalization. [Encoder steps](02-dense-encoder.md)

**What are Q, K, and V?** Each is a learned linear projection of the same layer's token states. Query–key dot products determine which source positions to attend to. The softmax weights mix their value vectors. One head has width 32, so it scales its logits by $\sqrt{32}$. In this equation, a query belongs to one token in one layer. The search query is the whole question encoded into a vector after pooling. [Attention equation](02-dense-encoder.md#inside-one-transformer-layer)

**Why can a word's representation change between passages?** Attention mixes the active tokens in that passage. For example, the final state of “reserve” can depend on neighboring words like “warranty” or “cash.” Pooling combines those contextual states into a text-level vector. [Encoder notes](02-dense-encoder.md)

**Why 384 dimensions, and what about the token limit?** Width 384 is defined by the pretrained checkpoint. The sentence-encoder cap is 256 WordPieces, while the backbone has 512 position embeddings. A 60-word chunk uses a whitespace word target. Subwords, specials, and the section prefix affect how much of it fits. [Tokenizer and input length](02-dense-encoder.md#tokenizer-and-input-length)

**Does the project train this model on its documents?** The checkpoint is pretrained and contrastively fine-tuned upstream. HAT-RAG uses it for inference. Adding documents changes the passage vectors and tree. It leaves the checkpoint weights fixed. [Training history](02-dense-encoder.md#training-versus-this-projects-inference)

**Why can we use a dot product for cosine?** Both nonzero vectors are normalized to length one, so the two norms in the cosine denominator multiply to one. A document and a query must also share the same encoder space. MiniLM and the feature-hashing fallback both emit 384 values, with different meanings at each coordinate. [Normalization and fallback](02-dense-encoder.md#from-token-matrix-to-a-single-vector)

**How do we check that the run used MiniLM?** Read the runtime `backend=...` line and the artifact's `embedding_model.backend`. A fallback artifact is appropriate for a demonstration of tree shape, or for retrieval using a matching fallback question encoder. The bundled finance tree and MiniLM-backed CLI are a verified pair for the main walkthrough. [Compatibility notes](02-dense-encoder.md#batching-fallback-and-model-compatibility)

## Construction and ranking

**How do we pick the number of clusters and the depth?** Each level starts with the ceiling of the current node count divided by target children, with a clamp near the last planned level. Spherical k-means assigns by maximum cosine and renormalizes each centroid after updating it. The builder promotes singleton children, stops at a single top node or the level limit, and can then assemble a global root. [Construction steps](03-tree-construction.md)

**Are a parent embedding and its cluster centroid the same thing?** The centroid represents the mean direction of the cluster members and guides assignments and extractive text selection. The parent is represented by a fresh MiniLM embedding of its chosen abstract. They capture related information through different operations. [Parent embeddings](03-tree-construction.md#cluster-summaries-and-parent-vectors)

**How do `alpha`, beam width, and top-k affect results?** Alpha controls the minimum similarity for cross-parent links during construction. The beam width bounds the abstract frontier during a pruning decision. Top-$k$ controls the number of final passages and also the number of top-cosine seeds used for leaf-neighbor expansion. The cluster count in k-means is a separate parameter. [Links](03-tree-construction.md#alpha-links-and-persistence) · [Query steps](04-query-and-retrieval.md#algorithm-4-in-five-steps)

**What if the beam prunes the right branch?** Entity postings can add a leaf outside the visited branch. Alpha or reading-order expansion can recover a related neighbor. If the answer passage stays outside the candidate pool, local PageRank cannot bring it back. This is one reason a focused search can miss evidence that full-corpus search finds. [Query and retrieval](04-query-and-retrieval.md)

**Why add PageRank after cosine search?** Cosine scores each passage against the query independently. PageRank spreads relevance from query-aligned seeds along relations among candidates. It can help a supporting passage that is near relevant evidence despite weaker text similarity to the question. Its score is a ranking signal and can propagate noise when graph edges are unhelpful. [Graph equation](04-query-and-retrieval.md#pagerank-here)

**What does the reported cost measure include?** `nodes_scored` counts unique embedding rows compared against the query, including scored abstracts. It omits unscored nodes traversed, the encoder forward pass, graph operations, and the API call. Latency reports a different measurement. [Evaluation metrics](06-evaluation.md#metrics-and-how-to-read-them)

**Is the build also sublinear?** Large-level alpha matching still compares pairs blockwise. This bounds peak matrix storage while retaining roughly quadratic pairwise work for that step. At query time, narrow routing can limit comparisons, and broad postings or a wide frontier can raise the cost. The published savings describe measured query behavior. [Build complexity](03-tree-construction.md#alpha-links-and-persistence) · [Scaling results](06-evaluation.md#reported-results-and-the-claim-each-supports)

## Generation, evaluation, and live demo

**Why are there two UIs?** The FastAPI Studio presents the tree, retrieval context, comparison and build tools. Streamlit's **Ask** flow calls the generator and displays a cited answer with evidence. The CLI also runs generation. Point out which interface you are using before describing the result. [Demo steps](05-generation-and-demo.md#live-walkthrough)

**Can the system hallucinate?** The answer model can produce an unsupported claim or cite an unrelated passage. Missing retrieval evidence can also force an incomplete answer. The grounded prompt asks the model to abstain when needed, and source provenance enables review of the actual evidence. Test a known answer and an undisclosed figure when presenting the difference. [Generation and direct API comparison](05-generation-and-demo.md)

**Why does HAT-RAG score fewer vectors but take longer than flat dense on the news benchmark?** Flat dense uses a fast contiguous matrix–vector multiply. HAT does dynamic frontier routing, entity lookups, candidate graph construction, and iterative ranking. In the reported CPU run that extra work outweighs the reduction in vector comparisons. [MultiHop results](06-evaluation.md#reported-results-and-the-claim-each-supports)

**What do the answer results actually prove?** On 45 held-out questions, Graph PPR achieved 46.7% answer accuracy, flat dense 44.4%, and HAT-RAG and collapsed search 35.6%. These are short-answer match rates on a small sample. The stronger general claim from the experiments is the measured reduction in vectors scored, with quality depending on corpus and query type. [Answer evaluation](06-evaluation.md#answer-evaluation)

**What would you improve first for hard comparisons?** Check which gold supporting facts are absent from the top results, then isolate where the loss occurs. Possible experiments include decomposing a multi-company question into subqueries, running a stronger encoder, or reranking a larger candidate pool. Use development questions to choose settings and rerun the same baselines on the held-out split. [Benchmark limitations](../algorithms/compare-algos/README.md#limitations)

**What is the clearest end-to-end demo answer?** Ask how Tesla establishes warranty reserves. The first retrieved passage in the verified trace is `TSLA#c4`. Point to vehicle delivery as the timing, and to historical repair claims and component failure modeling as the inputs to the estimate. Then explain how that passage reached the candidate graph and how the generator gets it as source `[1]`. [Verified trace](05-generation-and-demo.md#verified-cli-trace-on-the-shipped-finance-tree)
