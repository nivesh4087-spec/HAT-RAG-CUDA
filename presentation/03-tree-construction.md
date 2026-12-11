# 3. From embeddings to a hierarchical abstract tree

## Inputs and outputs

Algorithm 3 receives chunk records and their dense vectors. It creates one level-zero leaf per chunk. An internal node stores an abstract, its own vector, pointers to its children, and metadata such as keywords and the count of contributing documents. Each leaf keeps its original passage. In the shipped finance tree the level counts are 24 leaves, 5 first-level abstracts, 2 second-level abstracts, and 1 root. [Tree builder](../algorithms/algo3_hierarchical_abstract_tree.py) · [Finance tree artifact](../algorithms/hat_finance_tree_structure.json)

```mermaid
flowchart TD
    R[Root abstract] --> A[Abstract A]
    R --> B[Abstract B]
    A --> P[Passage P]
    A --> Q[Passage Q]
    B --> S[Passage S]
    B --> T[Passage T]
    Q -. alpha link .-> S
```

Solid edges represent parent–child membership. The dashed edge illustrates similarity across two parent clusters. The tree provides a hierarchy and the links provide additional routes between branches.

## Spherical k-means per level

For $n$ active nodes, the initial requested cluster count is $k = \lceil n/\text{target\_children}\rceil$. The builder clamps this to the valid range and can cap it on the final planned level when a single root is requested. This gives a target size for a cluster. Individual clusters vary in size.

1. **Normalize the inputs.** Stack the $n$ vectors as a matrix $X \in \mathbb{R}^{n \times d}$. Scale every nonzero row to unit length.
2. **Seed initial centers.** The code's k-means++-style routine selects a seeded random first point. Each later draw favors points far from their best current center, using weights proportional to $(1 - \max_c x_i^\top c)^2$. A running maximum updates with only the latest center.
3. **Assign every node.** Multiply $X C^\top$, where $C$ holds the $k$ unit centroids. Row $i$ chooses the cluster with the largest cosine score.
4. **Update centers.** Take the mean of the assigned vectors and project it back to unit length. If an empty cluster appears, reseed it using a poorly matched point. The Torch path groups updates with `index_add_` and checks convergence every four iterations or at the final iteration. The NumPy path checks each iteration. The default iteration limit is 50.
5. **Record the clustering result.** The builder can report cohesion, which is the mean cosine between each node and its assigned centroid. The reported inertia sums $1$ minus the best final similarity per point. [Spherical k-means implementation](../algorithms/algo3_hierarchical_abstract_tree.py)

**Why spherical?** The retrieval space is organized by direction. For unit vectors $x$ and $c$, $\lVert x-c\rVert_2^2 = 2 - 2x^\top c$. Normalizing the centroids at each update preserves the angular interpretation. One assignment pass costs about $O(nkd)$ for $d$ dimensions and $k$ centers.

## Cluster summaries and parent vectors

| Mode | How it makes the abstract |
|---|---|
| `extractive` | Split the child text into candidate sentences, encode them, and rank them by dot product against the cluster centroid. Select up to three qualifying sentences and put them back in input order. The selection logic has first-sentence or text-prefix fallbacks when the centroid, encoder, or sentence candidates are unavailable. |
| `hybrid` | Use stratified extraction. Choose the highest-scoring sentence available from each immediate child, then fill from remaining high-scoring sentences. The usual four-sentence limit can truncate coverage when there are more qualifying children than available slots. This mode copies selected sentences. |
| `llm` | Load the local BART-family encoder–decoder checkpoint, default `facebook/bart-large-cnn`. It receives bounded child text and decodes an abstractive summary. This path uses deterministic generation with one beam on CPU and four on CUDA. A generation exception can trigger extractive fallback. |
| `auto` | Attempt the cached local summarizer, with extractive mode available when the model cannot be loaded. |

`_build_level()` encodes each chosen abstract with MiniLM and uses that output as the **parent embedding**. The centroid determined cluster membership and can help select the text. The abstract embedding represents the text the parent actually stores. This makes the parent searchable in the same embedding space as leaves and questions. [Summarizer and `_build_level()`](../algorithms/algo3_hierarchical_abstract_tree.py)

A one-member cluster can promote its child directly. This avoids adding a redundant wrapper node and can make branch depths uneven. The builder repeats clustering and abstraction until it reaches one top node or the level limit. A remaining group of top nodes can receive a global root above it. [Tree builder](../algorithms/algo3_hierarchical_abstract_tree.py)

## Alpha links and persistence

After the parent pointers exist, the builder examines peers at the same stored level. A peer qualifies when its cosine score clears $\alpha$ and the two nodes have different parents, subject to the per-node link cap. A link between disjoint source-document sets is tagged `cross_document`. Other qualifying links are tagged `cross_cluster`. Stored links have a target node ID and rounded similarity. The indexing step symmetrizes link weights for the graph used in PageRank. [Tree builder](../algorithms/algo3_hierarchical_abstract_tree.py) · [Runtime graph construction](../algorithms/retrieval1_hat_beam_traversal.py)

- With a fixed `alpha`, the requested threshold applies. In `auto` mode, the builder takes the mean plus one standard deviation of eligible same-level similarities, clamped to $[0.35, 0.90]$.
- Large levels score pair similarities in row blocks. This bounds matrix storage while still doing pairwise similarity work. The large-level path keeps a bounded list of 64 candidate neighbors per row before filtering out same-parent peers. Medium-sized CUDA levels can compute top candidates on the GPU. These candidate limits can drop an eligible edge outside the retained list.
- `save_tree_json()` writes `HAT-v2`, the root IDs, node records, child IDs, links, encoder metadata, and metrics. Small indexes can store inline vectors. A large index can save one `float32` row per node to `.emb.npy`, with the row order recorded in the JSON. Keep the JSON and its matching sidecar together. [Cross-link and persistence code](../algorithms/algo3_hierarchical_abstract_tree.py)

**Panel answer on GPU use.** CUDA can accelerate encoder batches, clustering matrix multiplication, and parts of link construction. The build also includes text processing, metadata, summaries, and serialization. A CPU/GPU comparison should identify the corpus, summarizer, whether model loading is included, and the hardware actually available. [FastAPI build and race routes](../web_server.py) · [Device benchmark](../algorithms/compare-algos/run_device_benchmark.py)

## Demonstrate a fresh build

Run this from the repository root with the project environment active. It builds an extractive finance tree from the source files, saves and reloads it from a temporary directory, then prints the measured structure. The separate live retrieval walkthrough uses the shipped finance tree with BART-generated abstracts, so the two builds can produce different routes and ranks. [Finance inputs](../finance_data/reports) · [Live retrieval walkthrough](05-generation-and-demo.md#live-walkthrough)

```powershell
@'
from pathlib import Path
from tempfile import TemporaryDirectory

from algorithms.algo1_document_chunking import DocumentChunker, load_documents_corpus
from algorithms.algo3_hierarchical_abstract_tree import HierarchicalAbstractTreeBuilder
from algorithms.retrieval1_hat_beam_traversal import TreeIndex

docs = load_documents_corpus()
chunks = DocumentChunker(chunk_size=60, chunk_overlap=15).process_corpus(docs)
tree = HierarchicalAbstractTreeBuilder(summarizer_mode="extractive", device="cpu")
tree.build_tree(chunks)
print(tree.embedder.banner(), tree.level_counts())

with TemporaryDirectory() as tmp:
    path = Path(tmp) / "finance-demo.json"
    tree.save_tree_json(str(path))
    index = TreeIndex.from_json(path, embedder=tree.embedder, device="cpu")
    print("Reloaded", index.n_leaves, "leaves and", index.n_nodes, "total nodes")
'@ | python -
```

The verified CPU run produced a `24 × 384` leaf matrix, 32 total nodes, and 27 directed alpha-link records. The saved tree reloaded with all 24 leaves and 32 nodes. The shipped BART-based finance tree has 29 directed link records, so use the artifact actually loaded when quoting a link count.
