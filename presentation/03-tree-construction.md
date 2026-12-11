# 3. From embeddings to a hierarchical abstract tree

> The tree works like a table of contents we build from the text. If several passages discuss repair costs, we can group them and write one short summary for the group. A question about warranty costs can then lead us to that group and the passages inside it.

## Inputs and outputs

Algorithm 3 starts with the original passages and their embeddings. Each passage is a **leaf**, an item at the bottom of the tree. A group above it stores an **abstract** (a short summary), its own embedding, and links to its members, called its **children**. The top is the **root**. The saved finance tree has 24 passages, 5 first-level summaries, 2 second-level summaries, and 1 root. [Tree builder](../algorithms/algo3_hierarchical_abstract_tree.py) · [Finance tree artifact](../algorithms/hat_finance_tree_structure.json)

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

Solid lines show which group a passage belongs to. The dashed line shows an **alpha link**, which lets search jump between related passages in different groups.

## Spherical k-means per level

**Spherical k-means** groups items whose embeddings point in similar directions. Start with a few group centers, send each item to its closest center, then move each center to the average of its group's members. Repeat until the grouping settles or the step limit is reached.

**Example.** Imagine we have a group about repair costs and one about sales. A passage about warranty claims scores `0.8` against the first group's center and `0.3` against the second. It joins the repair-cost group. We then update the center to reflect all the passages now in that group. These are example topics and scores. In the actual build, the algorithm starts with embeddings and forms groups based on their similarity.

### If asked for the algorithm details

1. **Choose how many groups to make.** With $n$ items, start with $k = \lceil n/\text{target\_children}\rceil$. This is the item count divided by the target group size, rounded up. Groups can end up different sizes. The code can reduce the group count near the top to reach a single root.
2. **Make the vectors length one and pick starting centers.** The first center is chosen at random with a fixed seed so runs can be repeated. The k-means++-style rule favors starting points far from the centers picked so far, using weights proportional to $(1 - \max_c x_i^\top c)^2$.
3. **Assign each item to a group.** Multiply $X C^\top$, where $X$ contains item vectors and $C$ contains the group centers. Pick the group with the highest **cosine similarity** for each item.
4. **Move each center.** Average the vectors assigned to the group, then make the new center length one. If a group is empty, restart it at a point that fits its current group poorly. The default limit is 50 rounds. PyTorch checks whether the scores have settled every four rounds or at the last round. NumPy checks every round.
5. **Report how tight the groups are.** **Cohesion** is the average similarity between each item and its assigned center. **Inertia** adds up $1$ minus each item's best similarity, so a lower value means the items fit their centers more closely. [Spherical k-means implementation](../algorithms/algo3_hierarchical_abstract_tree.py)

**Why spherical?** Vectors of length one all sit on the surface of a sphere. That makes grouping about the direction in which each vector points. In the math, $\lVert x-c\rVert_2^2 = 2 - 2x^\top c$ for unit vectors. An assignment round compares $n$ items with $k$ centers using $d$ numbers per vector, so its cost is about $O(nkd)$.

## Cluster summaries and parent vectors

| Mode | How it makes the abstract |
|---|---|
| `extractive` | Copy up to three original sentences that best match the group's center. Keep them in their original order. The code can fall back to earlier sentences or a short piece of the input if it cannot rank sentences. |
| `hybrid` | Try to pick the best sentence from each member first. Then fill any free spots with the strongest remaining sentences. The usual four-sentence limit can leave some members out. |
| `llm` | Ask a local BART model, usually `facebook/bart-large-cnn`, to write a summary in its own words. The technical name is **abstractive summarization**. The input has a size limit. BART keeps one possible output at a time on CPU and four on CUDA, and the builder can fall back to sentence selection if generation fails. |
| `auto` | Try the locally cached summary model first. Use sentence selection if the model fails to load. |

The **centroid** is the average direction of the current group. It helps decide which passages belong together. After the group is formed, we save a summary for it and put that summary through MiniLM. The resulting **parent embedding** is what we compare with a question to decide whether to open the group. [Summarizer and `_build_level()`](../algorithms/algo3_hierarchical_abstract_tree.py)

If a group has just one item, the builder can carry that item to the next round directly. This saves a layer of wrapping and means branches can have different depths. The builder stops when it has one top item or reaches the level limit. It can add a root to bring any remaining branches together. [Tree builder](../algorithms/algo3_hierarchical_abstract_tree.py)

## Alpha links and persistence

An **alpha link** is a shortcut between items at the same level in different groups. The builder checks whether their similarity meets the cutoff $\alpha$ and keeps only a limited number of links per item. For example, passages in separate groups might both mention warranty costs. The link is tagged `cross_document` if their source documents have no overlap and `cross_cluster` otherwise. The saved link records the other item's ID and the similarity score. PageRank uses the link in both directions. [Tree builder](../algorithms/algo3_hierarchical_abstract_tree.py) · [Runtime graph construction](../algorithms/retrieval1_hat_beam_traversal.py)

- **Choosing the cutoff.** Set `alpha` to a number or use `auto`. The automatic rule takes the average similarity plus one standard deviation, a measure of how spread out the scores are. It keeps the result between 0.35 and 0.90.
- **Saving memory while building links.** For a large level, the builder compares items in batches so the full table of pair scores never needs to fit in memory at once. It keeps up to 64 possible neighbors per item before checking their groups. A qualifying match can be missed if it falls outside that list. Some levels can use the GPU to pick the top matches.
- **Saving the tree.** The `HAT-v2` JSON file stores passages, summaries, links, and build settings. Small trees can store embeddings there too. Large trees can save the embeddings separately in `.emb.npy`, with the JSON recording which row belongs to which item. Keep the two files together. [Cross-link and persistence code](../algorithms/algo3_hierarchical_abstract_tree.py)

**If asked where the GPU helps.** CUDA lets the program send batches of number calculations to the GPU. That can speed up making embeddings, comparing items with group centers, and looking for shortcuts. The total build time also includes reading text, making summaries, and saving the tree. When comparing CPU and GPU times, report the data, the summary mode, the hardware, and whether you counted model loading. [FastAPI build and race routes](../web_server.py) · [Device benchmark](../algorithms/compare-algos/run_device_benchmark.py)

## Demonstrate a fresh build

Run this from the repository root with the project environment active. It reads the finance reports, builds a tree using sentences copied from the reports, and checks that the saved tree loads again. The live search walkthrough uses the bundled tree with BART summaries. Those different summaries can change where a search goes and which passages it ranks first. [Finance inputs](../finance_data/reports) · [Live retrieval walkthrough](05-generation-and-demo.md#live-walkthrough)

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
