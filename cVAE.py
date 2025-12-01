# Conditional VAE (cVAE) for MNIST
# Trains a label-conditioned VAE and saves:
#  - Training loss curves (reconstruction + KL)
#  - Reconstruction examples
#  - Conditional samples for digits 0–9
#  - A combined grid of all digits

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

import numpy as np
import random

# ---------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

set_seed(42)

transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
    root="../_DATASETS", train=True, transform=transform, download=True
)
test_dataset = datasets.MNIST(
    root="../_DATASETS", train=False, transform=transform, download=True
)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

os.makedirs("results", exist_ok=True)

# ---------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------
class CVAE(nn.Module):
    def __init__(self, input_dim=784, label_dim=10, latent_dim=20):
        super(CVAE, self).__init__()
        self.latent_dim = latent_dim
        self.label_dim = label_dim

        # Encoder: input is image + label
        self.fc1 = nn.Linear(input_dim + label_dim, 400)
        self.fc_mu = nn.Linear(400, latent_dim)
        self.fc_logvar = nn.Linear(400, latent_dim)

        # Decoder: input is latent + label
        self.fc3 = nn.Linear(latent_dim + label_dim, 400)
        self.fc4 = nn.Linear(400, input_dim)

    def encode(self, x, y):
        inputs = torch.cat([x, y], dim=1)
        h1 = F.relu(self.fc1(inputs))
        mu = self.fc_mu(h1)
        logvar = self.fc_logvar(h1)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, y):
        inputs = torch.cat([z, y], dim=1)
        h3 = F.relu(self.fc3(inputs))
        return torch.sigmoid(self.fc4(h3))  # pixel values in [0, 1]

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, y), mu, logvar

def loss_function(recon_x, x, mu, logvar):
    # Reconstruction loss
    BCE = F.binary_cross_entropy(recon_x, x, reduction="sum")
    # KL divergence
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD, BCE, KLD

def one_hot(labels, num_classes=10):
    return F.one_hot(labels, num_classes).float()

# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------
def train_cvae(model, train_loader, epochs=10):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    recon_history = []
    kld_history = []

    print(f"Training cVAE for {epochs} epochs on device: {device}")
    model.train()
    for epoch in range(1, epochs + 1):
        train_loss = 0.0
        recon_epoch = 0.0
        kld_epoch = 0.0

        for x, y in train_loader:
            x = x.view(-1, 784).to(device)
            y_onehot = one_hot(y).to(device)

            optimizer.zero_grad()
            recon_x, mu, logvar = model(x, y_onehot)
            loss, bce, kld = loss_function(recon_x, x, mu, logvar)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            recon_epoch += bce.item()
            kld_epoch += kld.item()

        N = len(train_loader.dataset)
        recon_history.append(recon_epoch / N)
        kld_history.append(kld_epoch / N)

        print(
            f"Epoch {epoch:2d}, "
            f"Total Loss: {train_loss / N:.4f}, "
            f"Recon: {recon_history[-1]:.4f}, "
            f"KL: {kld_history[-1]:.4f}"
        )

    return recon_history, kld_history

def plot_cvae_loss(recon_hist, kld_hist, out_path="results/cvae_loss.png"):
    epochs = range(1, len(recon_hist) + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, recon_hist, label="Reconstruction Loss")
    plt.plot(epochs, kld_hist, label="KL Divergence")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (per sample)")
    plt.title("cVAE Training Loss (Recon + KL)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved cVAE loss curves to {out_path}")

# ---------------------------------------------------------------------
# Reconstructions
# ---------------------------------------------------------------------
def save_reconstructions(model, data_loader, out_path="results/cvae_recon.png", num_images=8):
    model.eval()
    with torch.no_grad():
        x, y = next(iter(data_loader))
        x = x.to(device)
        y_onehot = one_hot(y).to(device)
        x_flat = x.view(-1, 784)
        recon_x, _, _ = model(x_flat, y_onehot)
        recon_x = recon_x.view(-1, 1, 28, 28).cpu()

    num_images = min(num_images, x.size(0))

    fig, axes = plt.subplots(2, num_images, figsize=(1.2 * num_images, 3))
    for i in range(num_images):
        axes[0, i].imshow(x[i].cpu().squeeze(), cmap="gray")
        axes[0, i].axis("off")
        axes[0, i].set_title("Input", fontsize=8)

        axes[1, i].imshow(recon_x[i].squeeze(), cmap="gray")
        axes[1, i].axis("off")
        axes[1, i].set_title("Recon", fontsize=8)

    fig.suptitle("cVAE: Original vs Reconstructed", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved cVAE reconstructions to {out_path}")

# ---------------------------------------------------------------------
# Conditional sampling
# ---------------------------------------------------------------------
def sample_digit(model, digit, num_samples=8, out_path=None):
    model.eval()
    with torch.no_grad():
        z = torch.randn(num_samples, model.latent_dim).to(device)
        y = torch.full((num_samples,), digit, dtype=torch.long)
        y_onehot = one_hot(y).to(device)
        samples = model.decode(z, y_onehot).cpu().view(-1, 28, 28)

    fig, axes = plt.subplots(1, num_samples, figsize=(1.2 * num_samples, 2))
    for i, ax in enumerate(axes):
        ax.imshow(samples[i], cmap="gray")
        ax.axis("off")
    fig.suptitle(f"cVAE Samples for Digit {digit}", fontsize=12)
    plt.tight_layout()
    if out_path is not None:
        plt.savefig(out_path)
        print(f"Saved cVAE samples for digit {digit} to {out_path}")
    plt.close()

def sample_all_digits(model, num_samples=8, out_path="results/cvae_all_digits.png"):
    model.eval()
    with torch.no_grad():
        digits = torch.arange(10).repeat_interleave(num_samples)
        z = torch.randn(10 * num_samples, model.latent_dim).to(device)
        y_onehot = one_hot(digits).to(device)
        samples = model.decode(z, y_onehot).cpu().view(-1, 28, 28)

    fig, axes = plt.subplots(10, num_samples, figsize=(1.2 * num_samples, 10))
    for i in range(10):
        for j in range(num_samples):
            idx = i * num_samples + j
            ax = axes[i, j]
            ax.imshow(samples[idx], cmap="gray")
            ax.axis("off")
    fig.suptitle("cVAE Conditional Samples (Digits 0–9)", fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved combined cVAE samples grid to {out_path}")

# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
if __name__ == "__main__":
    model = CVAE().to(device)

    # Train
    recon_hist, kld_hist = train_cvae(model, train_loader, epochs=10)

    # Save loss curves
    plot_cvae_loss(recon_hist, kld_hist, out_path="results/cvae_loss.png")

    # Save reconstructions
    save_reconstructions(model, test_loader, out_path="results/cvae_recon.png")

    # Save conditional samples for each digit 0–9
    for d in range(10):
        out_path = f"results/cvae_digit{d}.png"
        sample_digit(model, digit=d, num_samples=8, out_path=out_path)

    # Save combined grid for all digits
    sample_all_digits(model, num_samples=8, out_path="results/cvae_all_digits.png")

    # (Optional) save model weights for reuse
    torch.save(model.state_dict(), "cvae_model.pth")
    print("cVAE model weights saved to cvae_model.pth")

    print("All cVAE results saved in 'results/' folder.")
