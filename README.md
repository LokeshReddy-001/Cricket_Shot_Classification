Cricket_Shot_Classification
#attention layer

Additive Attention Pooling for Cricket Shot Classification
This module is responsible for reducing the Bi-GRU's temporal feature
sequence into a single context vector using additive (Bahdanau-style)
attention pooling.

The project is part of a cricket shot classification pipeline where:
Video -> Preprocessing -> EfficientNet-B0 -> Bi-GRU -> Attention -> Classifier -> Shot

Role of This Module
The responsibility of this module is:

1. Receive the 30 temporal feature vectors produced by the Bi-GRU (256-dim each: 128 forward + 128 backward).
2. Score each vector's relevance using a single learned query vector (no decoder exists in this pipeline to generate a query, so it is a trainable parameter instead).
3. Convert the scores into attention weights via softmax (they sum to 1 across the 30 timesteps).
4. Compute a weighted sum of the 30 vectors -> a single 256-dimensional context vector.
5. Pass that context vector to the classifier, which maps it to one of 15 shot classes.

Why additive attention (not dot-product)
There is no decoder producing a fresh query at each step, so classic
seq2seq attention doesn't directly apply. We use "attention pooling":
one learned query vector, compared against the Bi-GRU's outputs
(Keys/Values), via an additive scoring function:

    e_i = v_a . tanh(W_q . q + W_k . k_i)

Additive attention avoids the score-scaling issue that raw dot-product
can hit on 256-dim vectors, and gives an extra learned nonlinearity for
scoring. A dot-product variant is worth benchmarking against this as a
follow-up experiment.

Overall Pipeline

```
      (B, 30, 1280)
            |
            v
    +---------------+
    |    Bi-GRU      |
    |                |
    +---------------+
            |
            v
      (B, 30, 256)
            |
            v
    +----------------+
    |Attention Pooling|
    |   (This module) |
    +----------------+
            |
            v
        (B, 256)
            |
            v
    +---------------+
    |   Classifier   |
    |                |
    +---------------+
            |
            v
    Shot Classification (15 classes)

```

Files
- attention_pooling.py — the AdditiveAttentionPooling module.
- attention_pooling_test.py — sanity check with dummy Bi-GRU output.
