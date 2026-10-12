# Cricket Shot Classification - Classifier

## Overview

This module performs the final classification of a cricket shot.

The classifier receives a 256-dimensional feature vector from the previous stages of the model and predicts one of 10 cricket shot classes.

The current version uses dummy input data for testing. Later, the dummy input will be replaced with the real 256-dimensional output from the temporal attention module.

## Model Flow

<img width="500" height="600" alt="image" src="https://github.com/user-attachments/assets/11c59c58-a151-415e-af98-a7aa50b4184c" />


## Input

The classifier accepts a 256-dimensional vector.

The vector represents learned information about the complete video sequence. The individual values do not directly correspond to specific properties such as bat angle or ball speed. Instead, they form a learned representation that can be used to distinguish between different cricket shots.

Example input:

[0.21, -0.43, 0.87, ..., 0.15]

## Classification Process

The 256-dimensional input is first passed through a fully connected (Dense) layer containing 128 neurons.

The ReLU activation function is then applied to introduce non-linearity.

Dropout with a rate of 0.3 is included as a regularization technique to reduce the risk of overfitting during training. It can be adjusted or removed during experimentation.

The resulting representation is passed to a final Dense layer containing 10 neurons. Each neuron corresponds to one cricket shot class.

Softmax converts the 10 outputs into probabilities. The class with the highest probability is selected as the final prediction.

## Output Classes

The classifier currently supports the following 10 cricket shots:

1. Cover Drive
2. Defensive
3. Flick
4. Hook
5. Late Cut
6. Lofted
7. Pull
8. Square Cut
9. Straight Drive
10. Sweep

## Current Testing

At the current development stage, a random 256-dimensional vector is generated using PyTorch and passed to the classifier.

The model is not trained yet, so predictions from the dummy input are only used to verify that the classifier and tensor dimensions work correctly.

## Project Structure

```text
cricket-shot-classification/
│
├── models/
│   └── classifier.py
│
├── test_classifier.py
│
└── README.md
```
## Contribution
Our significant contribution till now is creating a whole diverse dataset which contains crickshot10 and cricketshot10k dataset with around 10k videos with 10 shot classes.
The link of the dataset is mentioned here : https://www.kaggle.com/datasets/lokeshreddy700232/cricketshot-10-10k.
Our model performed well giving *87.25%* accuracy on the Test Data.
