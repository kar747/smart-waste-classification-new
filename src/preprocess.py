
"""Split the dataset and prepare PyTorch DataLoaders."""

import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader


def prepare_data(X, y, batch_size=32):

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    X_train = torch.tensor(
        X_train, dtype=torch.float32
    ).permute(0, 3, 1, 2) / 255.0

    X_val = torch.tensor(
        X_val, dtype=torch.float32
    ).permute(0, 3, 1, 2) / 255.0

    X_test = torch.tensor(
        X_test, dtype=torch.float32
    ).permute(0, 3, 1, 2) / 255.0

    y_train = torch.tensor(y_train, dtype=torch.long)
    y_val = torch.tensor(y_val, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False
    )

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False
    )

    return train_loader, val_loader, test_loader
