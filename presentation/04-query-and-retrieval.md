# 4. From a question to ranked evidence

> When someone asks about Tesla's warranty reserves, we start with the summaries that look most relevant. We also look up “Tesla” and follow links to related passages. Then we pick the passages that give the answer model the best evidence.

## Runtime index

`TreeIndex` loads the saved tree and makes it easy for the search to find a passage by ID, move between groups and their members, or read the next passage in the same report. It also builds an **entity index**. This is a lookup that maps names, acronyms, and IDs to the passages that mention them. For example, the entry for Tesla lists passages where the code found that name. Each list is called a **posting list**. Names that occur in more than half the passages are generally dropped, with a minimum cutoff of two. [TreeIndex and EntityIndex](../algorithms/retrieval1_hat_beam_traversal.py)

MiniLM turns the question into 384 numbers, just as it did for the saved passages and summaries. The search compares the question with selected items using **cosine similarity** and remembers the scores for this question. The FastAPI search endpoint uses the CPU. The supported CUDA path can keep the vector table on the GPU and return the computed scores to the CPU. [Query encoding and scoring](../algorithms/retrieval1_hat_beam_traversal.py) · [FastAPI index loader](../web_server.py)

## Algorithm 4 in five steps

1. **Choose which groups to open.** Start at the top of the tree. Compare a group's summary with the question if we need to choose between groups. In the demo, at one step we had five summaries to choose from. We followed the three best matches. That limit of three is the **beam width** $\beta$.
2. **Look up names from the question.** A useful passage could be in a group we skipped. The search also checks its lookup list for “Tesla.” In the demo, that list helped us recover one passage we hadn't reached yet.
3. **Check close neighbors.** For the best $k$ passages by similarity so far, look at the next or previous passage in the report and follow any alpha shortcuts. These shortcuts added two more passages in the demo.
4. **Reorder the passages we found.** A passage can be useful because it is linked to a strong match, even if it has fewer words in common with the question. **Personalized PageRank** uses those links to adjust the order. It ran on 16 passages in the demo.
5. **Pick the final passages.** With `k = 5`, the search returns up to five passages for the answer. A useful passage from a report we haven't used can get a **diversity bonus**. Tesla's warranty passage, `TSLA#c4`, came first in the demo. [Verified trace](05-generation-and-demo.md#verified-cli-trace-on-the-shipped-finance-tree)

**If asked about the limits.** The search tracks items it has already visited. If the number of summaries already fits the beam, it follows them without scoring them first. With `max_link` set, very long name lists can mark passages already found without pulling in every passage on the list. [Search implementation](../algorithms/retrieval1_hat_beam_traversal.py)

`PAPER_SPEC` lets us test the earlier version. It ranks by cosine similarity, follows alpha links, and gives the same bonus to any new source document. It skips the entity lookup and the step that adds adjacent passages. [Search steps and `PAPER_SPEC`](../algorithms/retrieval1_hat_beam_traversal.py)

## PageRank here

Say one passage is a strong match for “warranty reserves,” and it links to another passage about repair costs. PageRank gives starting points to strong similarity matches and passages matched by name. Then it passes some score along the links. A few rounds of this can move the repair-cost passage higher. It is called **personalized** because the starting scores depend on the current question. It can only reorder passages that search has already found.

### If asked how it works in the code

A name that appears in fewer passages gets more weight. If name $e$ appears in $df(e)$ of $N$ passages, its weight is $\log(N/df(e))$. This is **inverse document frequency**, or IDF. Two passages get the sum of the weights for the names they share. With a table $B$ that records which passages contain which names, the code computes this as $B\,\mathrm{diag}(\mathrm{idf})\,B^\top$ and drops connections from passages to themselves. For large trees, it builds this part of the graph only for passages found so far. [Entity graph code](../algorithms/retrieval1_hat_beam_traversal.py)

Let $P$ describe how much score each passage passes along each connection. The starting weights $p$ favor the highest cosine matches and passages linked by names in the question. On each round, the new scores combine those starting weights with scores received from linked passages.

$$
r_{t+1} = (1-\gamma)p + \gamma P^\top r_t.
$$

By default, $\gamma$ is 0.5, so the rule gives equal weight to the starting scores and the score passed along links. It stops when the total change is small enough or when it reaches its round limit. It then divides scores by the highest score. A displayed PageRank score of `1.000` means the passage reached the highest PageRank score among the passages found. [Personalized PageRank implementation](../algorithms/retrieval1_hat_beam_traversal.py)

When picking the final passages, the code can add a bonus of $\lambda\,w(d)$ for a source document $d$ we have yet to use. The report's strongest passage helps determine the size of the bonus. If the name lookup points to one or two reports, the bonus goes only to those reports. [Diversity ranking](../algorithms/retrieval1_hat_beam_traversal.py)

## Four retrieval paths in the experiment

| Method | Retrieval work | Outcome to explain |
|---|---|---|
| HAT-RAG | Search selected groups in the tree and use PageRank on the passages found. | Checks fewer embeddings on the large test sets, with extra work to choose branches and rank the matches. |
| Flat dense | Compare the question with every original passage. | A simple comparison method. It can use one fast operation to score all passages at once. |
| RAPTOR-style collapsed search | Compare the question with every passage and summary in one list. | Tests flattening the same saved HAT tree. A separate RAPTOR tree build is a different experiment. |
| Graph PPR | Score every passage and follow links in a graph covering all passages. | Can reach related material anywhere in the collection. The graph search covers more items. |

The comparison uses common text and embeddings. Review the [flat retriever](../algorithms/retrieval2_flat_dense.py), [collapsed retriever](../algorithms/retrieval3_raptor_collapsed_tree.py), and [Graph PPR retriever](../algorithms/retrieval4_graph_ppr.py) for their exact defaults.

**If asked how the work grows.** A narrow search can check only a few groups at each level of a well-shaped tree. Common names, lots of links, or a wide beam can make it check almost everything. The measured reduction depends on the data and settings. [Scaling and retrieval results](06-evaluation.md)
