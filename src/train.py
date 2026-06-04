import random
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report

from config import Config
from data_loader import load_binary_digits
from model import HybridQuantumClassifier
from plot_utils import (
    ensure_output_dir,
    plot_architecture,
    plot_confusion,
    plot_dataset_samples,
    plot_prediction_grid,
    plot_roc,
    plot_training_curves,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(model, loader, criterion):
    model.eval()
    losses, labels, probs = [], [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            loss = criterion(out, y)
            losses.append(loss.item())
            labels.extend(y.squeeze(1).numpy().tolist())
            probs.extend(out.squeeze(1).numpy().tolist())
    preds = [1 if p >= 0.5 else 0 for p in probs]
    return float(np.mean(losses)), accuracy_score(labels, preds), np.array(labels), np.array(probs), np.array(preds)


def main():
    config = Config()
    set_seed(config.random_seed)
    ensure_output_dir(config.output_dir)

    train_loader, test_loader, raw = load_binary_digits(config)
    X_train, X_test, y_train, y_test, img_train, img_test = raw

    model = HybridQuantumClassifier(config.n_qubits, config.n_quantum_layers)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(config.epochs):
        model.train()
        batch_losses = []
        for x, y in train_loader:
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        val_loss, val_acc, _, _, _ = evaluate(model, test_loader, criterion)
        history["train_loss"].append(float(np.mean(batch_losses)))
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch + 1:02d}/{config.epochs} | train_loss={history['train_loss'][-1]:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")

    val_loss, val_acc, y_true, y_prob, y_pred = evaluate(model, test_loader, criterion)
    print("\nFinal validation accuracy:", round(val_acc, 4))
    print(classification_report(y_true, y_pred, target_names=["Class 0", "Class 1"]))

    torch.save(model.state_dict(), config.output_dir / "qml_model.pt")

    plot_architecture(config.output_dir / "architecture.png")
    plot_dataset_samples(img_train, y_train, config.output_dir / "dataset_samples.png")
    plot_training_curves(history, config.output_dir / "training_curves.png")
    plot_confusion(y_true, y_pred, config.output_dir / "confusion_matrix.png")
    plot_roc(y_true, y_prob, config.output_dir / "roc_curve.png")
    plot_prediction_grid(img_test, y_true, y_prob, config.output_dir / "prediction_grid.png")


if __name__ == "__main__":
    main()
