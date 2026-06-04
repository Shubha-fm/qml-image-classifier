# Quantum Machine Learning Image Classifier

A GitHub-ready Python project for binary image classification using a hybrid quantum-classical neural network. The project uses the `sklearn` digits dataset, extracts compact image features, encodes them into a parameterized quantum circuit, and trains a classical decision layer on top of quantum expectation values.

## Project Features

- Hybrid quantum-classical image classifier using PennyLane and PyTorch
- Binary digit image classification, default task: digit `0` vs digit `1`
- Professional plots and graphs for a research paper or project report
- Clean folder structure suitable for GitHub upload
- Reproducible training script
- Sample generated outputs included

## Folder Structure

```text
qml_image_classifier/
├── data/                         # Optional local datasets
├── notebooks/                    # Optional notebooks
├── outputs/                      # Generated plots and trained model
├── src/
│   ├── config.py                 # Experiment configuration
│   ├── data_loader.py            # Dataset loading and preprocessing
│   ├── generate_sample_outputs.py# Creates sample plots without QML training
│   ├── model.py                  # Hybrid quantum-classical model
│   ├── plot_utils.py             # Plotting functions
│   └── train.py                  # Main training script
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

## Method Overview

The workflow is:

1. Load digit images from the `sklearn` digits dataset.
2. Select two classes, by default digits `0` and `1`.
3. Convert each 8×8 image into four quadrant-mean features.
4. Encode the four features into four qubits using angle embedding.
5. Apply a trainable variational quantum circuit.
6. Feed quantum expectation values into a small classical neural classifier.
7. Evaluate the model using accuracy, confusion matrix, ROC curve, and prediction examples.

## Quantum Circuit Design

The model uses:

- 4 qubits
- RY-based feature embedding
- Trainable `Rot` gates
- Circular CNOT entanglement
- Pauli-Z expectation measurements
- A PyTorch classifier head

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Training

From the project root:

```bash
python src/train.py
```

This will train the hybrid QML classifier and save plots in the `outputs/` folder.

## Generate Sample Plots Only

To generate the included professional figures without training the quantum model:

```bash
python src/generate_sample_outputs.py
```

## Output Figures

The project generates:

- `architecture.png`: hybrid QML architecture diagram
- `dataset_samples.png`: sample image grid
- `training_curves.png`: loss and accuracy curves
- `confusion_matrix.png`: classification confusion matrix
- `roc_curve.png`: ROC curve with AUC
- `prediction_grid.png`: prediction examples

## Upload to GitHub

```bash
git init
git add .
git commit -m "Initial quantum machine learning image classifier"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/qml-image-classifier.git
git push -u origin main
```

## Notes

This project is designed for academic demonstration and small-scale experimentation. For larger image datasets such as MNIST or medical images, add a stronger feature extractor or use quantum layers after a classical CNN embedding stage.
