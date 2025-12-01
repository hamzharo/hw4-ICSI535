"""
VAE latent space visualization and evaluation:

- t-SNE of latent space (colored by true digit labels)
- KNN classifier on latent features with ROC and PR curves
"""

import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.multiclass import OneVsRestClassifier

import numpy as np
import random

from VAE import VAE

# -------------------------------------------------------------------
# Reproducibility
# -------------------------------------------------------------------
def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


set_seed(42)

_device = "cuda" if torch.cuda.is_available() else "cpu"


# -------------------------------------------------------------------
# t-SNE of latent space (colored by true digit labels)
# -------------------------------------------------------------------
def viz_tsne_latent_space_digits(model, test_loader, n_samples=5000,
                                 out_path="results/vae_tsne_digits.png"):
    all_mu = []
    all_labels = []

    print("Encoding data and collecting latent vectors for t-SNE...")

    with torch.no_grad():
        for data, labels in test_loader:
            data = data.view(-1, 28 * 28).to(_device)
            mu, _ = model.encode(data)
            all_mu.append(mu.cpu())
            all_labels.append(labels)

            if len(torch.cat(all_mu)) >= n_samples:
                break

    all_mu = torch.cat(all_mu)[:n_samples]
    all_labels = torch.cat(all_labels)[:n_samples]

    print("Running t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    mu_2d = tsne.fit_transform(all_mu.numpy())

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        mu_2d[:, 0],
        mu_2d[:, 1],
        c=all_labels.numpy(),
        cmap="tab10",
        s=8,
    )
    plt.colorbar(scatter, ticks=range(10))
    plt.title("t-SNE of VAE Latent Space (z_dim=20)")
    plt.xlabel("t-SNE dim 1")
    plt.ylabel("t-SNE dim 2")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved t-SNE plot to {out_path}")


# -------------------------------------------------------------------
# KNN classifier on latent space with ROC & PR curves
# -------------------------------------------------------------------
def knn_classifier_with_roc_pr(
    model,
    test_loader,
    n_samples=5000,
    k=5,
    roc_out="results/vae_knn_roc.png",
    pr_out="results/vae_knn_pr.png",
):
    all_mu = []
    all_labels = []

    print("Encoding data and collecting latent vectors for KNN...")

    with torch.no_grad():
        for data, labels in test_loader:
            data = data.view(-1, 28 * 28).to(_device)
            mu, _ = model.encode(data)
            all_mu.append(mu.cpu())
            all_labels.append(labels)

            if len(torch.cat(all_mu)) >= n_samples:
                break

    X = torch.cat(all_mu)[:n_samples].numpy()
    y = torch.cat(all_labels)[:n_samples].numpy()

    # Binarize labels for multi-class ROC/PR
    y_bin = label_binarize(y, classes=np.arange(10))
    n_classes = y_bin.shape[1]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_bin, test_size=0.2, random_state=42
    )

    # One-vs-rest KNN classifier
    print("Training KNN classifier on latent codes...")
    knn = OneVsRestClassifier(KNeighborsClassifier(n_neighbors=k))
    knn.fit(X_train, y_train)
    y_score = knn.predict_proba(X_test)

    # ---------------- ROC curves ----------------
    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    plt.figure(figsize=(10, 6))
    for i in range(n_classes):
        plt.plot(fpr[i], tpr[i], label=f"Digit {i} (AUC = {roc_auc[i]:.2f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves (KNN on VAE Latent Space)")
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(roc_out)
    plt.close()
    print(f"Saved ROC curves to {roc_out}")

    # ---------------- Precision-Recall curves ----------------
    precision, recall, pr_auc = {}, {}, {}
    for i in range(n_classes):
        precision[i], recall[i], _ = precision_recall_curve(
            y_test[:, i], y_score[:, i]
        )
        pr_auc[i] = auc(recall[i], precision[i])

    plt.figure(figsize=(10, 6))
    for i in range(n_classes):
        plt.plot(
            recall[i],
            precision[i],
            label=f"Digit {i} (AUC = {pr_auc[i]:.2f})",
        )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves (KNN on VAE Latent Space)")
    plt.legend(loc="lower left", fontsize=8)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(pr_out)
    plt.close()
    print(f"Saved Precision-Recall curves to {pr_out}")


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    print(f"Using device: {_device}")

    # Load trained VAE
    model = VAE()
    model.load_state_dict(torch.load("vae_model.pth", map_location=_device))
    model.to(_device)
    model.eval()
    print("Loaded VAE weights from vae_model.pth")

    # MNIST test set
    transform = transforms.ToTensor()
    test_dataset = datasets.MNIST(
        "../_DATASETS", train=False, download=True, transform=transform
    )
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=True)

    # t-SNE & KNN (these are exactly what the homework asks for)
    viz_tsne_latent_space_digits(model, test_loader)
    knn_classifier_with_roc_pr(model, test_loader)

    print("All VAE visualization results saved in 'results/' folder.")
