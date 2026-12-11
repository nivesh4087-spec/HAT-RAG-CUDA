# 2. What runs inside the dense encoder

## The 30-second answer

> MiniLM turns a passage or a question into a list of 384 numbers. It splits the text into small pieces, looks at the surrounding words to understand each piece in context, then averages what it learned into one list. We can compare the numbers for a question with the numbers for a passage to see how closely their meanings match.

That list is called an **embedding**. The exact model is `sentence-transformers/all-MiniLM-L6-v2`. It is a BERT-style **bi-encoder**, which means it reads the question and each passage separately. We can save the passage embeddings when we build the tree and reuse them for later questions. `DenseEmbeddingModel` is the project's code for running the model on passages, summaries, and questions. [Project wrapper](../algorithms/algo3_hierarchical_abstract_tree.py) · [Model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

## Tokenizer and input length

1. **Prepare the text.** Add the section heading before a passage when one is available. Send summaries and questions as written.
2. **Split it into tokens.** A **token** is a unit the model reads. The BERT tokenizer lowercases the text and uses **WordPiece** to split words into known pieces. It gives every piece a vocabulary number and adds boundary markers such as `[CLS]` and `[SEP]`.
3. **Prepare a batch of texts.** Shorter texts get blank slots called **padding** so they can run together. The **attention mask** marks which slots the model should ignore. This version of MiniLM reads up to 256 tokens per input. The BERT backbone has 512 position slots, but this sentence encoder uses the shorter limit. A target of 60 words in the chunker is a separate count, since a word can take several tokens. [Tokenizer configuration](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/tokenizer_config.json) · [Backbone configuration](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/config.json) · [Model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

In the Tesla question, MiniLM read `warranty` as `warrant` and `##y`. The `##` marks a piece that continues the previous one. Running the full question produced 384 numbers stored as `float32`, with a vector length of `1.0`.

## Inside one Transformer layer

**Self-attention** lets each token use information from the other tokens in the same text. For example, the word `reserves` can pick up context from `warranty` in one passage and `cash` in another. **Bidirectional** means it can use words on either side. A layer does this 12 ways in parallel, called **attention heads**. MiniLM repeats the process through six layers.

### If asked about Q, K, and V

Each token produces three small lists of numbers for each head. **Query ($Q$)** describes the information the token is looking for. **Key ($K$)** is what other tokens compare against to find a match. **Value ($V$)** is the information a token passes along when it receives attention. These lists come from learned transformations called **linear projections**. Here a query belongs to one token. The search question has its own single embedding after the model finishes.

$$
\operatorname{Attention}(Q,K,V) =
\operatorname{softmax}_{\mathrm{keys}}\left(\frac{Q K^\top}{\sqrt{32}} + M\right)V.
$$

The first multiplication scores how well every token's query matches every token's key. With $T$ tokens, that is a $T \times T$ table per head. Dividing by $\sqrt{32}$ keeps large scores in check. The mask $M$ ignores padding. **Softmax** turns the scores into weights that add up to one. Multiplying by $V$ mixes the values from other tokens using those weights. [Transformer paper](https://arxiv.org/abs/1706.03762) · [BERT paper](https://arxiv.org/abs/1810.04805)

**Small attention example.** Say the weights for two tokens are $2/3$ and $1/3$, and the values to mix are 2 and 8. The result is $(2/3)\cdot2+(1/3)\cdot8=4$. A real head does this for lists of 32 numbers at every token position.

**Other details for follow-up questions.** Each input token starts with numbers for its identity, position, and segment. With $B$ texts of padded length $T$, the layer handles an array shaped $B \times T \times 384$. The outputs from the 12 heads are joined and projected back to width 384. A **feed-forward layer** processes each token with a 1,536-wide middle layer and GELU, a smooth nonlinear function. **Residual connections** add the earlier values back in, and **layer normalization** keeps the numbers on a steady scale. [Backbone configuration](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/config.json)

## From token matrix to a single vector

After the last layer, we have a list of 384 numbers for each token. **Masked mean pooling** averages those lists, leaving out padding. Now we have one list for the entire text. **L2 normalization** divides that list by its length so it has length one. This makes it easy to compare the direction of two embeddings using cosine similarity.

In the formula, $h_t$ is the final list of numbers for token $t$. The mask $m_t$ is 1 for a token we keep and 0 for padding.

$$
v = \frac{\sum_{t=1}^{T}m_t h_t}{\max(\sum_{t=1}^{T}m_t,\epsilon)},
\qquad e = \frac{v}{\max(\lVert v\rVert_2,\epsilon)}.
$$

With both vectors at length one, cosine similarity is just a **dot product**. Multiply matching numbers, then add the products. For the question $e_q$ and passage $e_i$, the code computes $e_q^\top e_i$. With $n$ passages, the saved table has $n$ rows and 384 columns.

**If asked where normalization happens in the code.** The model loads Transformer, Pooling, and Normalize in that order. `normalize_embeddings=False` in `_encode_raw()` turns off an extra library step. The model's Normalize module still runs. The project's wrapper converts to `float32` and applies its own normalization by default. [Checkpoint modules](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/modules.json) · [Pooling config](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/1_Pooling/config.json) · [Wrapper](../algorithms/algo3_hierarchical_abstract_tree.py)

## Training versus this project's inference

The project starts with a model that is already trained. In the original MiniLM training, a smaller model learned to copy how a larger model pays attention to words. This is called **distillation**. The makers of `all-MiniLM-L6-v2` then trained it further on pairs of text. **Contrastive training** taught the model to score a matching pair above other pairs in the batch, using cosine similarity and a loss called cross-entropy. In HAT-RAG we use the finished weights to compute embeddings. Running a trained model this way is called **inference**. [MiniLM paper](https://arxiv.org/abs/2002.10957) · [Checkpoint training details](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2#training-procedure)

## Batching, fallback, and model compatibility

- **Batching** means running several texts together. The default is 32 texts at a time on CPU and 128 on CUDA. The GPU can load weights in half precision, which uses fewer bytes per weight. We still save the vectors as `float32`. For repeated text, the wrapper looks up the saved vector using a BLAKE2b fingerprint of the exact text.
- **The fallback** is a backup that uses hashing. It counts individual words, pairs of words, and groups of four characters in 384 buckets. MiniLM and the backup both output 384 numbers. Search works as intended when the question and the saved passages use the same way of making those numbers.
- **How to check** which encoder ran. Read the encoder line printed in the terminal or the `embedding_model.backend` field in the saved tree. The bundled finance tree uses MiniLM. The bundled `hat_enterprise_tree_structure.json` uses the hashing backup. Use a matching encoder for questions, or rebuild the tree with the intended encoder. [Encoder wrapper](../algorithms/algo3_hierarchical_abstract_tree.py) · [Tree index loader](../algorithms/retrieval1_hat_beam_traversal.py)

**If asked about speed.** Each head compares each token with every other token, giving $T \times T$ attention scores. We do the work for passages and summaries when we build the tree and save the results. A search usually runs MiniLM for the question alone. A **cross-encoder** would read the question and a passage together each time. That can be useful for taking a closer look at a short list of results. [Transformer paper](https://arxiv.org/abs/1706.03762)
