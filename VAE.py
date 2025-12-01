'''
Variational Autoencoder (VAE) Tutorial - AI Class Lecture

(Comments unchanged – just code below updated for HW4)
'''

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import random

# ============================================================
# Reproducibility
# ============================================================
def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

set_seed(42)

# Device
_device = 'cuda' if torch.cuda.is_available() else 'cpu'


# ============================================================
# VAE Network Architecture
# ============================================================
class VAE(nn.Module):
    def __init__(self):
        super(VAE, self).__init__()
        # z_dim = 20
        self.fc1 = nn.Linear(28 * 28, 400)
        self.fc21 = nn.Linear(400, 20)  # mu
        self.fc22 = nn.Linear(400, 20)  # log_var
        self.fc3 = nn.Linear(20, 400)
        self.fc4 = nn.Linear(400, 28 * 28)

    def encode(self, x):
        h1 = torch.relu(self.fc1(x))
        return self.fc21(h1), self.fc22(h1)  # mu, log_var

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std  # z sample

    def decode(self, z):
        h3 = torch.relu(self.fc3(z))
        return torch.sigmoid(self.fc4(h3))

    def forward(self, x):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        recon = self.decode(z)
        return recon, mu, log_var


# ============================================================
# Loss: Reconstruction + KL Divergence
# ============================================================
def loss_function(recon_x, x, mu, log_var):
    # x and recon_x are already flat (batch, 28*28)
    BCE = nn.functional.binary_cross_entropy(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    return BCE + KLD


# ============================================================
# Train VAE
# ============================================================
def train_VAE(train_loader):
    model = VAE().to(_device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    print(f"Using device: {_device}")
    print(f"VAE z_dim = {model.fc3.in_features}")

    epochs = 10
    loss_history = []

    print(f"Start training {epochs} epochs.")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for batch_idx, (data, _) in enumerate(train_loader):
            data = data.view(-1, 28 * 28).to(_device)

            optimizer.zero_grad()
            recon_batch, mu, log_var = model(data)
            loss = loss_function(recon_batch, data, mu, log_var)
            loss.backward()
            train_loss += loss.item()
            optimizer.step()

        avg_loss = train_loss / len(train_loader.dataset)
        loss_history.append(avg_loss)
        print(f"Epoch {epoch + 1}, Loss: {avg_loss:.4f}")

    return model, loss_history


# ============================================================
# Save Loss Curve
# ============================================================
def save_vae_loss_curve(loss_history, out_path="results/vae_loss.png"):
    plt.figure(figsize=(6, 4))
    plt.plot(loss_history, marker='o')
    plt.xlabel("Epoch")
    plt.ylabel("Loss (BCE + KL)")
    plt.title("VAE Training Loss Curve")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# ============================================================
# Save Reconstructions (Original vs Reconstructed)
# ============================================================
def save_vae_reconstructions(model, data_loader, out_path="results/vae_recon.png"):
    model.eval()
    with torch.no_grad():
        data_iter = iter(data_loader)
        images, _ = next(data_iter)
        images = images[:8]  # first 8 examples
        flat = images.view(images.size(0), -1).to(_device)
        recon, _, _ = model(flat)
        recon = recon.view(-1, 1, 28, 28).cpu()

    images = images.cpu()

    plt.figure(figsize=(8, 4))
    for i in range(8):
        # original
        plt.subplot(2, 8, i + 1)
        plt.imshow(images[i].squeeze(), cmap='gray')
        plt.axis('off')
        if i == 0:
            plt.title("Original", fontsize=8)

        # reconstructed
        plt.subplot(2, 8, 8 + i + 1)
        plt.imshow(recon[i].squeeze(), cmap='gray')
        plt.axis('off')
        if i == 0:
            plt.title("Reconstructed", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# ============================================================
# Save Generated Samples from Latent Space
# ============================================================
def save_vae_samples(model, out_path="results/vae_samples.png"):
    model.eval()
    with torch.no_grad():
        z_dim = model.fc3.in_features  # should be 20
        z = torch.randn(64, z_dim).to(_device)
        samples = model.decode(z).cpu()
        samples = samples.view(64, 1, 28, 28)

    plt.figure(figsize=(8, 8))
    for i in range(64):
        plt.subplot(8, 8, i + 1)
        plt.imshow(samples[i].squeeze(), cmap='gray')
        plt.axis('off')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    # Make sure results folder exists
    os.makedirs("results", exist_ok=True)

    # Dataset
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(
        '../_DATASETS', train=True, download=True, transform=transform
    )
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

    # Train VAE
    model, loss_history = train_VAE(train_loader)

    # Save model weights
    torch.save(model.state_dict(), "vae_model.pth")
    print("VAE model weights saved to vae_model.pth")

    # Save required visualizations for HW4
    save_vae_loss_curve(loss_history)
    save_vae_reconstructions(model, train_loader)
    save_vae_samples(model)

    print("All VAE results saved in 'results/' folder.")
