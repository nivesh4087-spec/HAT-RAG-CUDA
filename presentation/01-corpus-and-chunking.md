# 1. From documents to leaf passages

## Inputs and identifiers

The finance walkthrough uses five condensed filing summaries in `finance_data/reports/`. The finance runner loads the `.txt` files as UTF-8 and uses each filename as its document ID. The synthetic benchmark generates technical dossiers with planted evidence. The MultiHop-RAG loader assigns article IDs and prepends publisher, date, and title information to the chunks from each news article. These are separate corpora with different question sets. [Finance runner](../algorithms/run_finance_rag.py) · [Synthetic benchmark corpus](../algorithms/compare-algos/synthetic_corpus.py) · [MultiHop data loader](../algorithms/compare-algos/multihop_corpus.py)

## Algorithm 1

1. **Read a document in order.** `split_sentences()` processes nonempty lines. Short recognized headings can change section metadata. For ordinary lines, a punctuation-and-whitespace regex finds sentence boundaries with guards for some abbreviations.
2. **Accumulate complete sentences.** The chunker adds the next sentence when it fits the current word target. When it would exceed that target, the chunker emits the current window and starts the next one. A very long sentence can exceed the target because the algorithm preserves the sentence as a unit.
3. **Carry a trailing overlap.** Starting at the last sentence of the previous window, carry as many whole trailing sentences as fit within the overlap budget. The exact overlap varies and can be zero.
4. **Assign the section and source fields.** The section most frequent among the window's sentences wins, with the earliest section breaking a tie. Each chunk carries the document ID, zero-based chunk index, section, text, word count, and content fingerprint.
5. **Create a stable chunk ID.** Hash the emitted text with SHA-256 and take the first ten hexadecimal characters. The ID has the form `<doc_id>_c<chunk_index>_<hash>`. The document and index anchor provenance. The fingerprint changes when the emitted text changes. [Algorithm 1 implementation](../algorithms/algo1_document_chunking.py)

### Example of the window rule

Suppose the target is 60 words, the overlap budget is 15 words, and the next three sentences have lengths 30, 12, and 27. The first chunk contains the first two sentences and has 42 words. Adding the third sentence would make 69, so the second chunk carries the 12-word sentence and appends the 27-word sentence. Its length is 39. The overlap is 12 words because the overlap operation moves whole sentences.

## What the next stage receives

| Field | Used by |
|---|---|
| `text` | Leaf content and, later, the evidence shown to the user or sent to the generator. |
| `section` | Source display and an optional text prefix before leaf encoding. |
| `doc_id` and `chunk_index` | Source tracking, adjacent-chunk edges, and document diversity. |
| `chunk_id` and `hash` | Node identity and provenance. The chunker emits overlapping windows as separate records. |
| `token_count` | A whitespace word count used as metadata. The encoder tokenizer measures WordPieces separately. |

The standalone chunker defaults to 40 target words and 12 overlap words. The finance build runner passes 60 and 15. Use the configuration of the specific build when explaining chunk counts. The bundled finance tree has 24 leaves across five filings. [Chunker defaults](../algorithms/algo1_document_chunking.py) · [Finance build settings](../algorithms/run_finance_rag.py) · [Persisted finance tree](../algorithms/hat_finance_tree_structure.json)

**Panel answer.** Chunk size controls how much local context the system can recover in one retrieval hit. Increasing it can preserve more context and can also mix separate facts or trigger encoder truncation. The overlap reduces boundary losses while adding near-duplicate text. The regex provides a practical sentence heuristic for the prepared text files. [Dense encoder input limits](02-dense-encoder.md#tokenizer-and-input-length)
