# 2. What runs inside the dense encoder

## The 30-second answer

> Give MiniLM the question “How does Tesla set its warranty reserves?” It breaks the sentence into small pieces and looks at how those pieces fit together. It combines what it learned into one list of 384 numbers. We do the same for the report passages. The search uses those lists to find passages close in meaning to the question.

That list is called an **embedding**. The exact model is `sentence-transformers/all-MiniLM-L6-v2`. It is a BERT-style **bi-encoder**, which means it reads the question and each passage separately. We can save the passage embeddings when we build the tree and reuse them for later questions. `DenseEmbeddingModel` is the project's code for running the model on passages, summaries, and questions. [Project wrapper](../algorithms/algo3_hierarchical_abstract_tree.py) · [Model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

| Inside MiniLM | What to say aloud |
|---|---|
| **WordPiece tokenization** | “Split the text into pieces the model knows. For example, this tokenizer splits `warranty` into `warrant` and `##y`.” |
| **Self-attention** | “Let each piece use clues from other pieces in the sentence. `Warranty` helps the model read `reserves` as money set aside for repairs.” |
| **Masked mean pooling** | “At this point each piece has its own list of numbers. Average those lists to get one list for the whole text. Ignore the blank slots added for batching.” |
| **L2 normalization** | “Rescale that final list so its vector length is one. Now the search can focus on how closely two vectors point in the same direction.” |

## Tokenizer and input length

1. **Prepare the text.** Add the section heading before a passage when one is available. Send summaries and questions as written.
2. **Split it into tokens.** A **token** is a unit the model reads. The BERT tokenizer lowercases the text and uses **WordPiece** to split words into known pieces. It gives every piece a vocabulary number and adds boundary markers such as `[CLS]` and `[SEP]`.
3. **Prepare a batch of texts.** Shorter texts get blank slots called **padding** so they can run together. The **attention mask** marks which slots the model should ignore. This version of MiniLM reads up to 256 tokens per input. The BERT backbone has 512 position slots, but this sentence encoder uses the shorter limit. A target of 60 words in the chunker is a separate count, since a word can take several tokens. [Tokenizer configuration](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/tokenizer_config.json) · [Backbone configuration](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/config.json) · [Model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

In the Tesla question, MiniLM read `warranty` as `warrant` and `##y`. The `##` marks a piece that continues the previous one. Running the full question produced 384 numbers stored as `float32`, with a vector length of `1.0`.

## Inside one Transformer layer

A **Transformer layer** takes the number lists for the current tokens and updates each one using clues from the others. A head can use words on both sides of a token. That's what **bidirectional** means. Each layer does this with 12 attention heads working in parallel. MiniLM has six layers, so the updated lists from one layer become the input to the next.

### If asked about Q, K, and V

Picture `reserves` looking for clues. Its **query ($Q$)** is a list of numbers used to compare with other tokens. Each other token has a **key ($K$)** used in that comparison, and a **value ($V$)** holding the information it can contribute. If a token gets a higher match score, its value has more influence on the update for `reserves`. MiniLM learns how to make these three lists during training. This is an illustration of the process. The actual attention scores come from the model's calculations.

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

**Two-number example.** Suppose the question vector is `(1, 0)` and two length-one passage vectors are `(0.8, 0.6)` and `(0, 1)`. Their similarity scores are `0.8` and `0`, respectively. The first is closer in direction, so the initial similarity check favors it. These are made-up numbers for the example. In the project, each vector has 384 numbers.

**If asked where normalization happens in the code.** The model loads Transformer, Pooling, and Normalize in that order. `normalize_embeddings=False` in `_encode_raw()` turns off an extra library step. The model's Normalize module still runs. The project's wrapper converts to `float32` and applies its own normalization by default. [Checkpoint modules](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/modules.json) · [Pooling config](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/1_Pooling/config.json) · [Wrapper](../algorithms/algo3_hierarchical_abstract_tree.py)

## Training versus this project's inference

The project starts with a model that is already trained. In the original MiniLM training, a smaller model learned to copy how a larger model pays attention to words. This is called **distillation**. The makers of `all-MiniLM-L6-v2` then trained it further on pairs of text. **Contrastive training** taught the model to score a matching pair above other pairs in the batch, using cosine similarity and a loss called cross-entropy. In HAT-RAG we use the finished weights to compute embeddings. Running a trained model this way is called **inference**. [MiniLM paper](https://arxiv.org/abs/2002.10957) · [Checkpoint training details](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2#training-procedure)

## Batching, fallback, and model compatibility

- **Batching** means running several texts together. The default is 32 texts at a time on CPU and 128 on CUDA. The GPU can load weights in half precision, which uses fewer bytes per weight. We still save the vectors as `float32`. For repeated text, the wrapper looks up the saved vector using a BLAKE2b fingerprint of the exact text.
- **The fallback** is a backup that uses hashing. It counts individual words, pairs of words, and groups of four characters in 384 buckets. MiniLM and the backup both output 384 numbers. Search works as intended when the question and the saved passages use the same way of making those numbers.
- **How to check** which encoder ran. Read the encoder line printed in the terminal or the `embedding_model.backend` field in the saved tree. The bundled finance tree uses MiniLM. The bundled `hat_enterprise_tree_structure.json` uses the hashing backup. Use a matching encoder for questions, or rebuild the tree with the intended encoder. [Encoder wrapper](../algorithms/algo3_hierarchical_abstract_tree.py) · [Tree index loader](../algorithms/retrieval1_hat_beam_traversal.py)

**If asked about speed.** Each head compares each token with every other token, giving $T \times T$ attention scores. We do the work for passages and summaries when we build the tree and save the results. A search usually runs MiniLM for the question alone. A **cross-encoder** would read the question and a passage together each time. That can be useful for taking a closer look at a short list of results. [Transformer paper](https://arxiv.org/abs/1706.03762)
