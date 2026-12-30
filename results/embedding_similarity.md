# Embeddings — what the vector holds

Model: `nomic-embed-text:v1.5` via Ollama. Dimensionality **768**, vector norm 1.000–1.000 (normalised).

## Cosine similarity for chosen pairs

| pair | kind | cosine |
|---|---|---|
| paraphrase-a ↔ paraphrase-b | paraphrase | +0.738 |
| opposite-a ↔ opposite-b | opposite | +0.845 |
| unrelated-a ↔ unrelated-b | unrelated | +0.413 |
| hindi-refund ↔ paraphrase-a | cross-lingual | +0.438 |
| code-snippet ↔ unrelated-a | code vs prose | +0.355 |

![similarity heatmap](embedding_similarity.png)

## What this shows

- Paraphrases score high (~0.7-0.9): the vector is closer to *meaning* than to wording.
- Opposites also score high: 'approved' and 'rejected' share topic and syntax. Embeddings capture relatedness, **not truth or polarity**. A retrieval system built only on cosine similarity will happily return a contradiction as a supporting document.
- The Hindi sentence lands near the English refund sentences, so the space is multilingual; that does not mean generation quality is equal across languages.
- A code snippet is far from prose even when the topic (refund) matches: register matters.

## Limitations

- 768 dimensions are not interpretable one by one; there is no 'refund axis' to read.
- Similarity is not entailment: high cosine between a claim and a document does not verify the claim.
- These vectors are for retrieval/classification, not for the chat model; `qwen3:8b` has its own internal embeddings that we cannot inspect this way.

Machine-readable: `results/embeddings.csv`.
