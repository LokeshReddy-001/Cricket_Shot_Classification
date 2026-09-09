# Cricket_Shot_Classification
# temporal feature extraction

# Bidirectional GRU Temporal Encoder

This module is responsible for capturing temporal relationships between video frames using a Bidirectional GRU.

The project is part of a cricket shot classification pipeline where:

Video → Preprocessing → EfficientNet-B0 → GRU → Attention → Shot Classification

## Role of This Module

The responsibility of this module is:

1. Receive 1280-dimensional spatial features for each frame.
2. Process the sequence of frames using a Bidirectional GRU.
3. Capture temporal dependencies between frames.
4. Generate a 256-dimensional temporal feature for every frame.
5. Return the extracted temporal features to the next stage.

---

## Overall Pipeline


                    Video
                      |
                      v
              +---------------+
              | Preprocessing  |
              |                |
              +---------------+
                      |
                      v
          (B, 30, 3, 224, 224)
                      |
                      v
              +---------------+
              | EfficientNet-B0|
              |                |
              +---------------+
                      |
                      v
              (B, 30, 1280)
                      |
                      v
              +---------------+
              |      GRU       |
              |   (This module)|
              +---------------+
                      |
                      v
              (B, 30, 256)
                      |
                      v
                  Attention
                      |
                      v
              Shot Classification
