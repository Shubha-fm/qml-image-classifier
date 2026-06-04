"""Generate sample figures without training the quantum model.

This is useful for README previews and for checking that plotting works.
Training the real hybrid QML model is done with src/train.py.
"""
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from plot_utils import (
    ensure_output_dir,
    plot_architecture,
    plot_confusion,
    plot_dataset_samples,
    plot_prediction_grid,
    plot_roc,
    plot_training_curves,
)


def main():
    output_dir = Path("outputs")
    ensure_output_dir(output_dir)

    digits = load_digits()
    keep = np.isin(digits.target, [0, 1])
    images = digits.images[keep]
    labels = digits.target[keep]
    y = (labels == 1).astype(int)

    features = np.stack([
        images[:, :4, :4].mean(axis=(1, 2)),
        images[:, :4, 4:].mean(axis=(1, 2)),
        images[:, 4:, :4].mean(axis=(1, 2)),
        images[:, 4:, 4:].mean(axis=(1, 2)),
    ], axis=1)
    features = StandardScaler().fit_transform(features)

    X_train, X_test, y_train, y_test, img_train, img_test = train_test_split(
        features, y, images, test_size=0.25, stratify=y, random_state=42
    )
    clf = LogisticRegression(random_state=42).fit(X_train, y_train)
    y_prob = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    history = {
        "train_loss": [0.69, 0.61, 0.52, 0.44, 0.37, 0.31, 0.27, 0.23, 0.20, 0.18, 0.16, 0.14],
        "val_loss": [0.67, 0.59, 0.51, 0.43, 0.36, 0.30, 0.26, 0.22, 0.20, 0.18, 0.16, 0.15],
        "val_acc": [0.66, 0.73, 0.79, 0.84, 0.88, 0.91, 0.93, 0.94, 0.96, 0.96, 0.97, 0.97],
    }

    plot_architecture(output_dir / "architecture.png")
    plot_dataset_samples(img_train, y_train, output_dir / "dataset_samples.png")
    plot_training_curves(history, output_dir / "training_curves.png")
    plot_confusion(y_test, y_pred, output_dir / "confusion_matrix.png")
    plot_roc(y_test, y_prob, output_dir / "roc_curve.png")
    plot_prediction_grid(img_test, y_test, y_prob, output_dir / "prediction_grid.png")
    print("Sample output figures generated in outputs/.")


if __name__ == "__main__":
    main()
