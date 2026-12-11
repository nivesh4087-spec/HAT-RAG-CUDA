# 4. From a question to ranked evidence

## Runtime index

`TreeIndex` loads the saved hierarchy, normalizes the embedding rows, and builds node-ID lookups, level and leaf arrays, and parent–child adjacency. It derives neighboring passages from consecutive chunk indices in the same document. The entity index builds postings from heuristics such as accounting-standard IDs, acronyms, proper-noun phrases, and document tags. Entities that appear in more than half the leaves are generally dropped, with a minimum posting cutoff of two. [TreeIndex and EntityIndex](../algorithms/retrieval1_hat_beam_traversal.py)

The question is encoded into a 384-dimensional vector with the same encoder as the index. `TreeIndex.score()` computes cosine by multiplying selected normalized matrix rows by that vector. The per-question similarity cache records each unique node scored. On the supported CUDA path, the matrix can stay on the device while the batch of candidate scores is returned to host code. The FastAPI search endpoint loads its online index on CPU. [Query encoding and scoring](../algorithms/retrieval1_hat_beam_traversal.py) · [FastAPI index loader](../web_server.py)

## Algorithm 4 in five steps

| Step | What the current default retriever does |
|---|---|
| 1. Descend | Expand the roots' children, collect reached leaves, and consider alpha-linked abstract peers. If the abstract frontier exceeds the beam width $\beta$, score and keep the best $\beta$. A frontier that fits the beam can expand without scoring its abstracts. A visited set avoids duplicate routing and scoring. |
| 2. Link entities | Extract entities from the query and add matching leaves from the inverted index. With `max_link` set, very broad postings only mark matching leaves already in the pool. Narrow postings can add new candidates from a pruned branch. |
| 3. Expand | From the current top-$k$ leaves by cosine, add previously unseen leaf neighbors through alpha links or adjacent reading order. Expansion uses one neighborhood from that set of seeds. |
| 4. Propagate | Build the graph induced by the candidate leaves and rank with personalized PageRank. The graph combines cosine-weighted alpha links, weighted reading-order edges, and shared-entity weights. |
| 5. Select | Greedily select the top $k$ leaves using their rank plus an optional bonus for a new source document. In the default retriever, the document's strongest candidate controls how much of the diversity bonus it receives. |

`PAPER_SPEC` reproduces the earlier settings for comparison. It uses cosine ranking, alpha expansion, and a flat new-document bonus, with entity seeding and reading-order expansion disabled. The default settings include the later graph and entity improvements. [Search steps and `PAPER_SPEC`](../algorithms/retrieval1_hat_beam_traversal.py)

## PageRank here

For an entity $e$ found in $df(e)$ out of $N$ leaves, the code gives it weight $\log(N/df(e))$. Two leaves sharing several entities receive the sum of their weights. Let $B$ be the leaf–entity incidence matrix. The entity weight matrix can be computed as $B\,\mathrm{diag}(\mathrm{idf})\,B^\top$ with the self-pair weights removed. For large trees, HAT forms this product only on the candidate rows. [Entity graph code](../algorithms/retrieval1_hat_beam_traversal.py)

Let $W$ be the weighted, symmetric candidate graph and $P$ its row-normalized transition matrix. The restart distribution $p$ gives mass to the strongest cosine seeds and to entity-linked candidates. The iteration is

$$
r_{t+1} = (1-\gamma)p + \gamma P^\top r_t.
$$

The default damping $\gamma$ is 0.5. The iteration stops when the L1 change is below tolerance or the iteration cap is reached. The code uses sparse multiplication for a sparse graph and then scales ranks by the largest rank. A displayed score of `1.000` can mean the top normalized PageRank score. It expresses relative rank in the pool, with no probability calibration. [Personalized PageRank implementation](../algorithms/retrieval1_hat_beam_traversal.py)

The selection step adds $\lambda\,w(d)$ when a candidate's document $d$ has yet to be selected. With gating enabled, $w(d)$ depends on that document's strongest candidate relative to the best document score. If entity links point to one or two target documents, only those documents receive the bonus. This lets a relevant second filing enter a multi-document result while limiting novelty rewards for weak matches. [Diversity ranking](../algorithms/retrieval1_hat_beam_traversal.py)

## Four retrieval paths in the experiment

| Method | Retrieval work | Outcome to explain |
|---|---|---|
| HAT-RAG | Routes through the tree and scores the leaves reached through routing, entities, and expansion. Walks their candidate graph. | Fewer scored vectors in reported large-corpus runs. Routing and graph overhead still affect latency. |
| Flat dense | Scores all leaf passages and selects the highest cosine results in the benchmark's default dense mode. | Simple exact-search baseline with a fast matrix–vector multiply. The implementation also exposes optional keyword mixing and diversity reranking. |
| RAPTOR-style collapsed search | Scores leaves and abstracts as one candidate list over the same saved HAT tree. | Measures the effect of collapsing the shared index into a flat search. The benchmark uses this collapsed-search variant in place of a separate RAPTOR tree build. |
| Graph PPR | Builds a corpus-wide passage graph from shared entities, semantic neighbors, and reading order. Scores every leaf before the personalized walk. | Can recover links across a pruned tree branch, with whole-corpus graph work. |

The comparison uses common text and embeddings. Review the [flat retriever](../algorithms/retrieval2_flat_dense.py), [collapsed retriever](../algorithms/retrieval3_raptor_collapsed_tree.py), and [Graph PPR retriever](../algorithms/retrieval4_graph_ppr.py) for their exact defaults.

**Panel answer on complexity.** Under modest branching and a narrow beam, a balanced tree allows scoring a small frontier per level, and the number of levels grows slowly. The implemented candidate count also depends on broad entity postings, cross-links, and the actual tree shape. Large posting lists or a wide beam can bring the workload close to an exhaustive scan. The reported node-count reduction is empirical. [Scaling and retrieval results](06-evaluation.md)
