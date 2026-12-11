# 7. Technical review questions

For a first practice run, answer these four questions aloud. What does MiniLM do? Why build the tree? How did we find the Tesla passage? What did the benchmark show? Then use the other questions to practise follow-ups.

## Encoder and input representation

**What runs inside the dense encoder?** First, MiniLM splits `warranty` into pieces such as `warrant` and `##y`. That's **tokenization**. Then each piece uses clues from the other words. That's **self-attention**. Next, the model averages the number lists for those pieces into one 384-number list. That's **pooling**. Finally, it rescales the list to length one so we can compare its direction with other lists. That's **normalization**. [Encoder steps](02-dense-encoder.md)

**What are Q, K, and V?** A token's **query** is what information it is looking for. A **key** is what other tokens compare against to find a match. A **value** is the information that gets passed along. The model compares queries to keys with dot products. Softmax turns the scores into weights for mixing the values. These queries belong to individual tokens. The search query is the whole question. [Attention equation](02-dense-encoder.md#inside-one-transformer-layer)

**Why can the same word get different numbers in different passages?** MiniLM reads the words around it. “Reserve” means something different near “warranty” than it does near “cash.” Attention gives each word information from its neighbors. Pooling combines what the model learned about the whole passage. [Encoder notes](02-dense-encoder.md)

**Why 384 numbers? How much text fits?** The model we chose was designed to return 384 numbers. It reads up to 256 tokens here. A token may be a word or part of one, so a passage's word count and token count can differ. The section heading and boundary markers also take up room. [Tokenizer and input length](02-dense-encoder.md#tokenizer-and-input-length)

**Does the project train this model on its documents?** We load MiniLM already trained and use it to make embeddings. This is called **inference**. A new document gives us new passages to store and group. The model's learned settings stay fixed. [Training history](02-dense-encoder.md#training-versus-this-projects-inference)

**Why can we use a dot product for cosine similarity?** Cosine similarity compares the directions of two vectors. We already made both vectors length one, so the division by their lengths becomes division by one. All that remains is the dot product. Use the same encoder for the question and the passages so the numbers are comparable. [Normalization and fallback](02-dense-encoder.md#from-token-matrix-to-a-single-vector)

**How do we check which encoder ran?** Read `backend=...` in the terminal and `embedding_model.backend` in the saved tree. The finance demo tree and its command-line search both use MiniLM. If the tree was made with the hashing backup, use the same backup for the question or rebuild the tree. [Compatibility notes](02-dense-encoder.md#batching-fallback-and-model-compatibility)

## Construction and ranking

**Why build a tree at all?** A full scan compares the question with every passage. In the tree we first compare it with summaries of groups, then follow groups that look helpful. For the Tesla question, we also look up “Tesla” and check shortcuts. In the demo those two steps found three more passages altogether. [Verified trace](05-generation-and-demo.md#verified-cli-trace-on-the-shipped-finance-tree)

**How do we choose how many groups to make?** Divide the number of items by the target number per group and round up. Spherical k-means assigns items to their closest group centers and updates those centers. We repeat the grouping on the next level until we reach the top or hit the level limit. The builder can add a root to join any remaining groups. [Construction steps](03-tree-construction.md)

**What is the difference between a group center and a parent embedding?** The group center, or **centroid**, comes from averaging the item vectors. It helps decide which items go together. To get the parent embedding, we write the group summary and run that text through MiniLM. [Parent embeddings](03-tree-construction.md#cluster-summaries-and-parent-vectors)

**What do `alpha`, beam width, and top-k mean?** Alpha says how similar two items must be to get a shortcut between their branches. Beam width says how many promising summaries we follow at once. Top-$k$ says how many final passages we want. It also sets how many promising passages we use to look for neighbors along the way. [Links](03-tree-construction.md#alpha-links-and-persistence) · [Query steps](04-query-and-retrieval.md#algorithm-4-in-five-steps)

**What if the search skips the branch with the answer?** Name lookup can still find a matching passage there. A shortcut or a link to the next passage in a report can also recover it. If those steps miss it, PageRank only has the passages already found to work with. [Query and retrieval](04-query-and-retrieval.md)

**Why add PageRank after checking similarity?** Some supporting passages use different words from the question. PageRank gives them a chance to move up when they are linked to strong matches. A poor link can also move up a passage that turns out to be unhelpful. [Graph equation](04-query-and-retrieval.md#pagerank-here)

**What does “nodes scored” count?** It counts each passage or summary whose embedding was compared with the question, once. The time spent choosing branches and ranking passages appears in the separate search-time measurement. Encoding the question and calling the answer API are timed separately from the search. [Evaluation metrics](06-evaluation.md#metrics-and-how-to-read-them)

**Does building the tree save the same amount of work as searching it?** Building the shortcuts still compares pairs of items at each level. On large levels we do it in batches to use less memory. A search can check far fewer items once the tree and links are saved. How much it saves depends on the tree and the search settings. [Build complexity](03-tree-construction.md#alpha-links-and-persistence) · [Scaling results](06-evaluation.md#reported-results-and-the-claim-each-supports)

## Generation, evaluation, and live demo

**What do the two interfaces show?** FastAPI Studio shows the tree and how the search found its passages. It also has comparison and build tools. Streamlit's **Ask** screen and the command-line tool can send those passages to an answer model and show a cited answer. [Demo steps](05-generation-and-demo.md#live-walkthrough)

**Can the system hallucinate?** Yes. A model can give a detail the reports never say or cite a passage that talks about something else. We ask it to say when the passages provide too little information. We can open the cited passage to check what it actually says. [Generation and direct API comparison](05-generation-and-demo.md)

**How can HAT-RAG check fewer items and still take longer?** Flat search can compare all passages in one fast calculation. HAT has extra steps to choose branches, look up names, and follow links. On the news test, those extra steps took more time than the comparisons they saved. [MultiHop results](06-evaluation.md#reported-results-and-the-claim-each-supports)

**What can we say about answer quality?** On 45 news questions, Graph PPR matched the expected short answer 46.7% of the time, flat search 44.4%, and HAT-RAG and collapsed search 35.6%. HAT's clearest gain in these tests was checking fewer items on the larger sets. Which method found the best evidence depended on the documents and questions. [Answer evaluation](06-evaluation.md#answer-evaluation)

**What would you try for a question comparing two companies?** First check whether the results contain the facts for both companies. If one is often missing, try splitting the question into one search per company and combining the evidence. Test the change on practice questions, then compare methods again on the final test set. [Benchmark limitations](../algorithms/compare-algos/README.md#limitations)

**What is the clearest demo answer?** Ask how Tesla sets its warranty reserves. Show `TSLA#c4`, the first result in the verified search. It says Tesla sets up the reserves at vehicle delivery using past repair claims and estimates of how parts might fail. Explain that the model receives this passage as source `[1]`. [Verified trace](05-generation-and-demo.md#verified-cli-trace-on-the-shipped-finance-tree)
