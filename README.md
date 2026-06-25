# alzheimers-mri-classifier
**Alzheimer's disease detector using a CNN trained on brain MRI scans — built with TensorFlow and scikit-learn.**

# 🧠 Alzheimer's MRI Classification Model

A deep learning model that classifies brain MRI scans to detect signs of Alzheimer's disease using a Convolutional Neural Network (CNN) built with TensorFlow/Keras.

## Overview

This project trains a binary image classifier on MRI brain scan images to distinguish between Alzheimer's and non-Alzheimer's cases. It was built as part of a computer science coursework project and demonstrates a full ML pipeline from data loading to model evaluation.

## Features

- Grayscale MRI image loading and preprocessing
- Data augmentation to improve model generalization
- CNN architecture with 3 convolutional layers
- Binary classification (Alzheimer's vs. No Alzheimer's)
- Model evaluation with accuracy, confusion matrix, and classification report
- Training history plots for accuracy and loss

## Model Architecture

```
Conv2D(32) → MaxPooling
Conv2D(64) → MaxPooling
Conv2D(128) → MaxPooling
Flatten → Dense(128) → Dropout(0.5) → Dense(1, sigmoid)
```

## Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- scikit-learn
- Pillow (PIL)
- Matplotlib

## Dataset

MRI brain scan images organized into class folders (e.g. `Alzheimer's/` and `Non-Alzheimer's/`). Place the dataset in a folder named `MRI/` in the root directory.

You can use the [Alzheimer's Dataset on Kaggle](https://www.kaggle.com/datasets/tourist55/alzheimers-dataset-4-class-of-images).

## Getting Started

### Prerequisites

```bash
pip install pandas pillow numpy scikit-learn tensorflow matplotlib
```

### Run

```bash
python cs3term4_project.py
```

Or open the notebook in Google Colab.

## Results

The model is evaluated on a held-out 20% test set and outputs:
- Test accuracy
- Confusion matrix
- Precision, recall, and F1-score per class
- Accuracy and loss curves over 10 epochs

## Future Improvements

- Extend to multi-class classification (mild, moderate, severe)
- Try transfer learning with ResNet or EfficientNet
- Build a simple web interface to upload and classify scans
- Increase training epochs and tune hyperparameters
