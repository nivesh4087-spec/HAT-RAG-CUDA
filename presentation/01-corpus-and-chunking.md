# 1. From documents to leaf passages

> The Tesla report talks about several things. When someone asks about warranties, we want to show the few lines about warranties. We cut the report into short passages so the search can return those lines with their source.

## Inputs and identifiers

The finance demo uses five short summaries of company filings in `finance_data/reports/`. The program reads the `.txt` files as UTF-8 and uses each filename as its **document ID**. The synthetic test uses made-up technical reports with known facts planted in them. The MultiHop-RAG test uses news articles and adds the publisher, date, and title at the start of each passage. Each document collection, or **corpus**, has its own test questions. [Finance runner](../algorithms/run_finance_rag.py) · [Synthetic benchmark corpus](../algorithms/compare-algos/synthetic_corpus.py) · [MultiHop data loader](../algorithms/compare-algos/multihop_corpus.py)

## Algorithm 1

1. **Read the report in order.** `split_sentences()` skips blank lines and recognizes some short headings. It uses a text pattern, called a **regex**, to spot likely sentence endings and handle some abbreviations.
2. **Group whole sentences.** Add sentences up to the target length. If the next one would put the group over the target, save what we have and start another group. A single long sentence can exceed the target because we keep it whole.
3. **Repeat a little text across the boundary.** Copy as many whole sentences from the end of the last passage as the overlap limit allows. This can keep a fact and its explanation together. If none fit, the overlap is zero.
4. **Record where the passage came from.** Store the filename, the passage number starting at zero, the text, and the word count. Use the section that contributed the most sentences, with ties going to the earlier section.
5. **Give the passage an ID.** SHA-256 makes a digital fingerprint of the text. We use its first ten hexadecimal characters in `<doc_id>_c<chunk_index>_<hash>`. The filename and passage number locate the source. The hash helps distinguish different text at that location. [Algorithm 1 implementation](../algorithms/algo1_document_chunking.py)

### Example of the window rule

Suppose the target is 60 words, with up to 15 words of overlap. The next three sentences are 30, 12, and 27 words long. The first two fit together at 42 words. Adding the third would bring that to 69, so we start a second chunk. It contains the repeated 12-word sentence and the new 27-word sentence, for 39 words.

## What the next stage receives

In the demo, `TSLA#c4` means the Tesla report's chunk numbered 4. Counting starts at zero, so it is the fifth chunk. That chunk contains the warranty policy. We keep the passage text so we can show it later, and hand a copy of the text to MiniLM to make the embedding. [Verified trace](05-generation-and-demo.md#verified-cli-trace-on-the-shipped-finance-tree)

| Field | Used by |
|---|---|
| `text` | The original passage we can show or send as evidence. |
| `section` | The heading we display and may add before sending text to the encoder. |
| `doc_id` and `chunk_index` | The filename and passage number. The search also uses them to find the next or previous passage in the same report. |
| `chunk_id` and `hash` | The label and text fingerprint. Overlapping passages each get their own record. |
| `token_count` | Here this counts words separated by spaces. MiniLM counts word pieces later. |

The standalone chunker defaults to 40 target words and 12 overlap words. The finance build runner passes 60 and 15. Use the configuration of the specific build when explaining chunk counts. The bundled finance tree has 24 leaves across five filings. [Chunker defaults](../algorithms/algo1_document_chunking.py) · [Finance build settings](../algorithms/run_finance_rag.py) · [Persisted finance tree](../algorithms/hat_finance_tree_structure.json)

**If asked why size matters.** A longer passage can keep more of an explanation together. It can also mix different facts, or be long enough that MiniLM cuts off its end. Overlap helps when a useful sentence lands near a boundary, at the cost of storing some text twice. [Dense encoder input limits](02-dense-encoder.md#tokenizer-and-input-length)
