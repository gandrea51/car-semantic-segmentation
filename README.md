# Car Semantic Segmentation Web App (Multi-Model & Uncertainty Mapping)

This repository contains a Computer Vision application focused on car semantic segmentation. 

Not just pixel-level predictions, but also the model's level of confidence (**predictive entropy**, **uncertainty at the boundaries**). The user uploads an image, selects a trained model, and performs an in-depth analysis of the points where the network expresses certainty—or, conversely, encounters ambiguity.

## 📊 Visual Comparison: DeepLab vs. MIT
Example of model behaviors:

### 1. DeepLab Architecture Output
![DeepLab Segmentation and Uncertainty Results](images/training/deeplab-infer.png)

### 2. MIT Architecture Output
![MIT Segmentation and Uncertainty Results](images/training/mit-infer.png)

## 📊 Dataset Analysis & Training Performance
Two preliminary tasks:

### 1. Class distribution
Analysis of the pixel distribution for each class, to evaluate the balance between vehicle body, wheels, windows, and background.
![Class distribution in the dataset](images/dataset-distribution.png)

### 2. Training metrics and weight analysis
Monitoring of network convergence and the distribution of model weights during training.
![Model Weight Metrics](images/weight-heatmap.png)


## 🛠️ Features & Interactive Web Dashboard
- **Image Upload & Model Selection:** Upload road scenes and instantly swap between different trained architectures (DeepLab and MIT variants).
- **Advanced Metrics Visualization:**
  - **Overlap Display:** The original frame overlaid with the predicted multi-class car masks.
  - **Predictive Entropy:** A visual heatmap indicating pixel-level informational metrics.
  - **Model Uncertainty:** Explicit boundary error maps exposing where the network is architecturally ambiguous.
- **Component-Level Masking:** Separate class extractions for the car body, wheels, and windows (as shown in the segmented panels).
- **Downloadable Maps:** One-click download options for all three processed visual data outputs directly from the UI.
- **Custom Training:** Architectures trained from scratch, optimized for crisp edge detection and structural boundaries.

## Technologies Used
- **Deep Learning Framework:** Python & PyTorch
- **Computer Vision Processing:** OpenCV, NumPy, Matplotlib
- **Web Interface:** FastAPI
- **Model Architectures:** DeepLab, MIT-based networks

## Project Structure
```text
├── dataset/                  # Dataset loading and custom processing scripts
│   ├── dataset.py
│   ├── inference.py
│   ├── test.py
│   ├── train.py
│   └── transform.py          # Data augmentation and image transformations
├── images/                   # Documentation assets and README illustrations
├── model/                    # Core neural network architecture definitions
├── network/                  # Trained model checkpoints (weights)
│   ├── deeplab.pth
│   ├── mit.pth
│   └── resnext.pth
├── static/                   # Static frontend assets for the web dashboard
├── utils/                    # Helper scripts for metrics, analysis and extra features
│   ├── analyze.py            # Uncertainty and entropy computation logic
│   ├── benchmark.py
│   ├── check.py
│   ├── demo.py               # Core application / web dashboard execution script
│   ├── infer.py
│   ├── llm.py                # Post-processing textual explainer (Experimental)
│   └── weight.py
├── venv/                     # Python virtual environment (ignored in production)
├── network.txt
└── weight.txt
```

## How It Works (Brief Overview)
Image processing. Calculation of the standard argmax to isolate classes (bodywork, wheels, windows); evaluation of raw probability distributions for each pixel (mathematical entropy and variance for uncertainty maps).

## License
This project is licensed under the MIT License - see the LICENSE file for details.
