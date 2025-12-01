import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import random
import os
from sklearn.decomposition import PCA     # allowed per homework requirements

# ============================================================
# Set seeds for reproducibility
# ============================================================
def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

set_seed(42)

# ============================================================
# Autoencoder Architecture
# ============================================================
class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(28*28, 128),
            nn.ReLU(True),
            nn.Linear(128, 64),
            nn.ReLU(True),
            nn.Linear(64, 12),
            nn.ReLU(True),
            nn.Linear(12, 3)        # latent space (3D)
        )
        self.decoder = nn.Sequential(
            nn.Linear(3, 12),
            nn.ReLU(True),
            nn.Linear(12, 64),
            nn.ReLU(True),
            nn.Linear(64, 128),
            nn.ReLU(True),
            nn.Linear(128, 28*28),
            nn.Sigmoid()
        )

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out, z


# ============================================================
# Train Autoencoder
# ============================================================
def train_ae(train_loader):
    model = Autoencoder()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    num_epochs = 5
    loss_list = []

    print(f"Training Autoencoder for {num_epochs} epochs...")

    for epoch in range(num_epochs):
        epoch_loss = 0

        for data in train_loader:
            img, _ = data
            img = img.view(img.size(0), -1)

            output, _ = model(img)
            loss = criterion(output, img)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        loss_list.append(avg_loss)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")

    return model, loss_list


# ============================================================
# Save Loss Curve
# ============================================================
def save_loss_curve(loss_list):
    plt.figure(figsize=(6,4))
    plt.plot(loss_list, label='Training Loss')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Autoencoder Training Loss Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/ae_loss.png")
    plt.close()


# ============================================================
# Save Reconstruction Visualization
# ============================================================
def save_reconstruction_images(model, train_loader):
    test_imgs = next(iter(train_loader))[0][:5]

    with torch.no_grad():
        test_flat = test_imgs.view(test_imgs.size(0), -1)
        recon, _ = model(test_flat)
        recon = recon.view(-1, 1, 28, 28)

    fig, axes = plt.subplots(2, 5, figsize=(10,4))
    for i in range(5):
        axes[0, i].imshow(test_imgs[i].squeeze(), cmap='gray')
        axes[0, i].set_title("Original")
        axes[0, i].axis('off')

        axes[1, i].imshow(recon[i].squeeze(), cmap='gray')
        axes[1, i].set_title("Reconstructed")
        axes[1, i].axis('off')

    plt.tight_layout()
    plt.savefig("results/ae_recon.png")
    plt.close()


# ============================================================
# Save PCA (2D) Latent Space Scatter Plot
# ============================================================
def save_latent_pca(model, data_loader):
    model.eval()

    latents = []
    labels = []

    with torch.no_grad():
        for img, y in data_loader:
            img = img.view(img.size(0), -1)
            _, z = model(img)
            latents.append(z.numpy())
            labels.append(y.numpy())

    latents = np.concatenate(latents, axis=0)
    labels = np.concatenate(labels, axis=0)

    # PCA from 3 → 2 dimensions
    pca = PCA(n_components=2)
    z2 = pca.fit_transform(latents)

    plt.figure(figsize=(8,6))
    scatter = plt.scatter(z2[:,0], z2[:,1], c=labels, cmap="tab10", s=5)
    plt.colorbar(scatter, label="Digit Label")
    plt.title("PCA of Autoencoder Latent Space (2D)")
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.tight_layout()
    plt.savefig("results/ae_latent_pca.png")
    plt.close()


# ============================================================
# Main Execution
# ============================================================
if __name__ == "__main__":

    # Create results folder
    os.makedirs("results", exist_ok=True)

    # Load MNIST
    transform = transforms.Compose([transforms.ToTensor()])
    train_data = datasets.MNIST(root="../_DATASETS", train=True, download=True, transform=transform)
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

    # Train autoencoder
    model, loss_list = train_ae(train_loader)

    # Save outputs
    torch.save(model.state_dict(), "ae_model.pth")
    save_loss_curve(loss_list)
    save_reconstruction_images(model, train_loader)
    save_latent_pca(model, train_loader)

    print("All Autoencoder results saved in /results folder.")
