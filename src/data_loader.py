import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def load_binary_digits(config):
    """Load sklearn digits and keep two classes for a compact QML demo."""
    digits = load_digits()
    X = digits.images
    y = digits.target

    keep = np.isin(y, config.binary_digits)
    X = X[keep]
    y = y[keep]

    # Relabel the two selected digits as 0 and 1.
    y = (y == config.binary_digits[1]).astype(np.float32)

    # Downsample 8x8 images to four simple features using quadrant means.
    features = np.stack([
        X[:, :4, :4].mean(axis=(1, 2)),
        X[:, :4, 4:].mean(axis=(1, 2)),
        X[:, 4:, :4].mean(axis=(1, 2)),
        X[:, 4:, 4:].mean(axis=(1, 2)),
    ], axis=1)

    scaler = StandardScaler()
    features = scaler.fit_transform(features).astype(np.float32)

    X_train, X_test, y_train, y_test, img_train, img_test = train_test_split(
        features, y, X, test_size=config.test_size, stratify=y, random_state=config.random_seed
    )

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train).unsqueeze(1))
    test_ds = TensorDataset(torch.tensor(X_test), torch.tensor(y_test).unsqueeze(1))

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False)

    return train_loader, test_loader, (X_train, X_test, y_train, y_test, img_train, img_test)
