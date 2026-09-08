# Cricket_Shot_Classification
#spatial feature extraction

# EfficientNet-B0 Feature Extractor for Cricket Shot Classification

This module is responsible for extracting visual features from preprocessed video frames using a pretrained EfficientNet-B0 model.

The project is part of a cricket shot classification pipeline where:

Video → Preprocessing → EfficientNet-B0 → GRU → Shot Classification

## Role of This Module

The responsibility of this module is:

1. Receive preprocessed video frames.
2. Pass each frame through EfficientNet-B0.
3. Extract a 1280-dimensional feature vector for every frame.
4. Preserve the temporal order of the frames.
5. Return the extracted features in a format that can be directly passed to the GRU.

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
              |     (This      |
              |     module)    |
              +---------------+
                      |
                      v
              (B, 30, 1280)
                      |
                      v
              +---------------+
              |      GRU       |
              |                |
              +---------------+
                      |
                      v
              Shot Classification
