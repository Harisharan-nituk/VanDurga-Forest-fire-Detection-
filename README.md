# VanDurga: Forest Fire Detection

Notebook experiment that classifies forest-fire video clips. Frames are sampled from each video, ResNet-50 extracts visual features, and a GRU sequence model predicts the clip label.

## Contents

- `VandurgaClassificationCNN_RNN.ipynb` — Colab notebook with dataset prep, feature extraction, GRU training, and an LSTM comparison
- `VanDurga.pptx` — project presentation

## Approach

1. Load labeled videos and sample a fixed number of frames from each clip
2. Extract frame features with a pretrained ResNet-50 backbone
3. Train a GRU sequence model on those features
4. Compare against an LSTM sequence model on the same split

The notebook also records training, validation, and test accuracy for both sequence models. Review those cells before quoting a headline metric.

## Run

Open the notebook in Google Colab or Jupyter, install the TensorFlow/Keras dependencies from the first cells, and point the dataset paths at your local video folders.

## Stack

Python, TensorFlow, Keras, ResNet-50, GRU, LSTM, OpenCV
