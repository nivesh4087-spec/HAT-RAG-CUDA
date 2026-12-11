# 2. What runs inside the dense encoder

## The 30-second answer

> We use `sentence-transformers/all-MiniLM-L6-v2`, a pretrained BERT-style bi-encoder. Its tokenizer splits text into WordPieces. Six layers of bidirectional multi-head self-attention contextualize the tokens. Masked mean pooling averages the unpadded token states into one 384-dimensional vector. L2 normalization makes cosine similarity a dot product, which we use for both clustering and retrieval.

`DenseEmbeddingModel` wraps `SentenceTransformer`. The inputs are chunk text, abstract text, or question text. The model runs the same forward pass separately for each input. The saved vectors allow future queries to reuse the work done on the corpus. [Project wrapper](../algorithms/algo3_hierarchical_abstract_tree.py) · [Model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

## Tokenizer and input length

1. **Construct the string.** For leaves, `encode_chunks()` prefixes the section when present. The builder encodes parent abstract text directly. `TreeIndex.encode_query()` passes the question as written.
2. **Tokenize with the uncased BERT tokenizer.** Basic tokenization and greedy WordPiece splitting map text to vocabulary IDs. A token can be a complete word or a subword. The model receives boundary tokens such as `[CLS]` and `[SEP]`, plus padding as required for the batch. The attention mask distinguishes real tokens from padding.
3. **Apply the sentence-encoder length limit.** The default checkpoint truncates at 256 WordPieces. The backbone has 512 position embeddings. A chunk target such as 60 whitespace words describes a separate stage and cannot guarantee a token limit, especially with a long sentence or a section prefix. [Tokenizer configuration](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/tokenizer_config.json) · [Backbone configuration](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/config.json) · [Model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

On the cached checkpoint, tokenizing the Tesla demo question before adding boundary tokens gave `how`, `does`, `tesla`, `set`, `its`, `warrant`, `##y`, `reserves`, `?`. The `##y` continues the preceding subword. The final CPU result was a `float32` vector of shape `(384,)` with L2 norm `1.0`.

## Inside one Transformer layer

The input embedding for each token combines a learned token embedding, position embedding, and segment embedding. For batch size $B$ and sequence length $T$, the hidden-state tensor has shape $B \times T \times 384$. The checkpoint has six encoder layers. Each layer has 12 attention heads, each with width $384/12 = 32$, and a feed-forward layer with intermediate width 1,536 and GELU activation. [Backbone configuration](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/config.json)

For each head, learned linear projections form queries $Q$, keys $K$, and values $V$ from the same layer input. Here a *query* is a projection of a token state. A whole user question is a string that produces many such token states.

$$
\operatorname{Attention}(Q,K,V) =
\operatorname{softmax}_{\mathrm{keys}}\left(\frac{Q K^\top}{\sqrt{32}} + M\right)V.
$$

$QK^\top$ gives $T \times T$ scores per head. The mask $M$ suppresses padded key positions. Dividing by the square root of the head width keeps logits on a workable scale. The softmax distributes weight over input positions, and multiplying by $V$ mixes their information into each output token. The attention is bidirectional across unpadded tokens. The heads are concatenated and projected back to width 384. Residual connections and layer normalization surround the attention and feed-forward sublayers. [Transformer paper](https://arxiv.org/abs/1706.03762) · [BERT paper](https://arxiv.org/abs/1810.04805)

**Small attention example.** If two allowed positions receive logits $\log 2$ and $0$, softmax gives weights $2/3$ and $1/3$. With scalar values 2 and 8, the mixed value is $(2/3)\cdot2+(1/3)\cdot8=4$. Real heads mix 32-dimensional values this way at every token position.

## From token matrix to a single vector

Let $h_t$ be the final-layer hidden state at position $t$ and $m_t$ the padding mask with values 0 and 1. The checkpoint uses mean pooling over positions that the mask retains, followed by L2 normalization.

$$
v = \frac{\sum_{t=1}^{T}m_t h_t}{\max(\sum_{t=1}^{T}m_t,\epsilon)},
\qquad e = \frac{v}{\max(\lVert v\rVert_2,\epsilon)}.
$$

The loaded modules are Transformer, mean Pooling, and Normalize. `DenseEmbeddingModel._encode_raw()` passes `normalize_embeddings=False` to the library's encode call, which controls an additional encode-time normalization. The checkpoint's own Normalize module still runs. The wrapper converts the result to `float32` and also applies its own optional row normalization, enabled by default. For $n$ chunks, the output matrix is $n \times 384$. For unit vectors $e_q$ and $e_i$, the cosine is $e_q^\top e_i$. [Checkpoint modules](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/modules.json) · [Pooling config](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/1_Pooling/config.json) · [Wrapper](../algorithms/algo3_hierarchical_abstract_tree.py)

## Training versus this project's inference

MiniLM's published compression method distills the teacher's attention distributions and value relations into a smaller student. The public `all-MiniLM-L6-v2` model then fine-tunes the MiniLM backbone on paired text with a contrastive objective. Within a training batch, cosine similarity scores are used to identify the matching partner through cross-entropy. The project loads those weights for forward inference and builds an index over the resulting embeddings. [MiniLM paper](https://arxiv.org/abs/2002.10957) · [Checkpoint training details](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2#training-procedure)

## Batching, fallback, and model compatibility

- The wrapper defaults to batches of 32 texts on CPU and four times that batch setting on CUDA. Its CUDA path can load half-precision weights. The saved vectors are `float32`. Exact input strings are cached by a BLAKE2b digest so repeated inputs can reuse a vector.
- The fallback maps word unigrams, word bigrams, and character four-grams into 384 signed hash buckets. This gives a deterministic lexical vector. Equal output dimensions across the fallback and MiniLM only establish shape compatibility. Search quality depends on queries and indexed passages using the same vector space.
- Check the **encoder banner** and the saved JSON field `embedding_model.backend`. The bundled finance tree records MiniLM, while the bundled `hat_enterprise_tree_structure.json` records the hashing fallback. The query loader accepts an encoder separately, so select a matching backend or rebuild the index with the intended encoder before drawing conclusions from a demo. [Encoder wrapper](../algorithms/algo3_hierarchical_abstract_tree.py) · [Tree index loader](../algorithms/retrieval1_hat_beam_traversal.py)

**Panel answer on scaling.** Attention creates $T \times T$ scores per head, while linear projections and feed-forward layers have a separate cost. The offline build pays the encoder cost for chunks and abstracts. Online search normally encodes one question and scores saved vectors. With a cross-encoder, each question–passage pair would go through attention jointly, which is useful as a possible reranking stage on a smaller set. [Transformer paper](https://arxiv.org/abs/1706.03762)
