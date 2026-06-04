from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc


def ensure_output_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def plot_dataset_samples(images, labels, output_path):
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    axes = axes.ravel()
    for ax, img, label in zip(axes, images[:10], labels[:10]):
        ax.imshow(img, cmap="gray")
        ax.set_title(f"Digit: {int(label)}")
        ax.axis("off")
    fig.suptitle("Sample Input Images", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history, output_path):
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(epochs, history["train_loss"], marker="o", label="Training loss")
    ax1.plot(epochs, history["val_loss"], marker="o", label="Validation loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.25)
    ax2 = ax1.twinx()
    ax2.plot(epochs, history["val_acc"], marker="s", linestyle="--", label="Validation accuracy")
    ax2.set_ylabel("Accuracy")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="center right")
    fig.suptitle("Hybrid QML Training Performance", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(y_true, y_pred, output_path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Class 0", "Class 1"])
    ax.set_yticklabels(["Class 0", "Class 1"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix", fontweight="bold")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc(y_true, y_prob, output_path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, linewidth=2, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_prediction_grid(images, y_true, y_prob, output_path):
    fig, axes = plt.subplots(3, 4, figsize=(10, 7))
    axes = axes.ravel()
    for ax, img, label, prob in zip(axes, images[:12], y_true[:12], y_prob[:12]):
        pred = int(prob >= 0.5)
        ax.imshow(img, cmap="gray")
        ax.set_title(f"True: {int(label)} | Pred: {pred}\nP(class 1)={prob:.2f}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Prediction Examples", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_architecture(output_path):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.axis("off")
    boxes = [
        (0.05, 0.55, "8×8\nDigit Image"),
        (0.25, 0.55, "Feature\nExtraction"),
        (0.45, 0.55, "Quantum\nEmbedding"),
        (0.65, 0.55, "Variational\nCircuit"),
        (0.84, 0.55, "Classical\nClassifier"),
    ]
    for x, y, text in boxes:
        rect = plt.Rectangle((x, y), 0.13, 0.24, fill=False, linewidth=2)
        ax.add_patch(rect)
        ax.text(x + 0.065, y + 0.12, text, ha="center", va="center", fontsize=11, fontweight="bold")
    for x in [0.18, 0.38, 0.58, 0.78]:
        ax.annotate("", xy=(x + 0.06, 0.67), xytext=(x, 0.67), arrowprops=dict(arrowstyle="->", lw=2))
    ax.text(0.45, 0.27, "Hybrid quantum-classical workflow for image classification", ha="center", fontsize=13)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
