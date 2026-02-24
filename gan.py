import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

df = pd.read_csv('data.csv', encoding='latin1', low_memory=False)
x = df['no2'].dropna().values.astype(np.float32)

a_r, b_r = 1.0, 0.9
z = x + a_r * np.sin(b_r * x)

z_mean, z_std = z.mean(), z.std()
z_norm = (z - z_mean) / z_std

NOISE_DIM = 16
HIDDEN = 128
BATCH = 256
EPOCHS = 6000
LR = 2e-4
DEVICE = 'cpu'


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(NOISE_DIM, HIDDEN),
            nn.LeakyReLU(0.2),
            nn.Linear(HIDDEN, HIDDEN),
            nn.LeakyReLU(0.2),
            nn.Linear(HIDDEN, 1),
        )

    def forward(self, noise):
        return self.net(noise)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, HIDDEN),
            nn.LeakyReLU(0.2),
            nn.Linear(HIDDEN, HIDDEN),
            nn.LeakyReLU(0.2),
            nn.Linear(HIDDEN, 1),
            nn.Sigmoid(),
        )

    def forward(self, z_sample):
        return self.net(z_sample)


G = Generator().to(DEVICE)
D = Discriminator().to(DEVICE)

opt_G = optim.Adam(G.parameters(), lr=LR, betas=(0.5, 0.999))
opt_D = optim.Adam(D.parameters(), lr=LR, betas=(0.5, 0.999))

bce = nn.BCELoss()
real_tensor = torch.tensor(z_norm, dtype=torch.float32).unsqueeze(1).to(DEVICE)

g_losses, d_losses = [], []

for epoch in range(1, EPOCHS + 1):
    idx = torch.randint(0, len(real_tensor), (BATCH,))
    real_batch = real_tensor[idx]

    noise = torch.randn(BATCH, NOISE_DIM).to(DEVICE)
    fake_batch = G(noise).detach()

    d_real = D(real_batch)
    d_fake = D(fake_batch)

    loss_D = bce(d_real, torch.ones_like(d_real)) + bce(d_fake, torch.zeros_like(d_fake))

    opt_D.zero_grad()
    loss_D.backward()
    opt_D.step()

    noise = torch.randn(BATCH, NOISE_DIM).to(DEVICE)
    fake_batch = G(noise)
    d_fake_for_g = D(fake_batch)
    loss_G = bce(d_fake_for_g, torch.ones_like(d_fake_for_g))

    opt_G.zero_grad()
    loss_G.backward()
    opt_G.step()

    g_losses.append(loss_G.item())
    d_losses.append(loss_D.item())

    if epoch % 1000 == 0:
        print(f"Epoch {epoch} | D-loss: {loss_D.item():.4f} | G-loss: {loss_G.item():.4f}")

G.eval()
with torch.no_grad():
    noise_eval = torch.randn(10000, NOISE_DIM)
    z_fake_norm = G(noise_eval).squeeze().numpy()

z_fake = z_fake_norm * z_std + z_mean

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(g_losses, label='Generator Loss', alpha=0.7, color='tomato')
ax.plot(d_losses, label='Discriminator Loss', alpha=0.7, color='steelblue')
ax.set_xlabel('Epoch')
ax.set_ylabel('BCE Loss')
ax.set_title('GAN Training Loss Curves')
ax.legend()
ax.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('gan_loss_curves.png', dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(z, bins=120, density=True, alpha=0.5, color='steelblue', label='Real z')
ax.hist(z_fake, bins=120, density=True, alpha=0.5, color='tomato', label='Generated z_f = G(noise)')
ax.set_xlabel('z')
ax.set_ylabel('Density')
ax.set_title('PDF Estimation via GAN')
ax.legend()
ax.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig('gan_distribution.png', dpi=150)
plt.close()

# part 3 
from scipy.stats import gaussian_kde

G.eval()
with torch.no_grad():
    noise_large = torch.randn(50000, NOISE_DIM)
    z_large_norm = G(noise_large).squeeze().numpy()

z_large = z_large_norm * z_std + z_mean

kde = gaussian_kde(z_large, bw_method='scott')

z_grid = np.linspace(z_large.min(), z_large.max(), 1000)
p_h = kde(z_grid)

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(z, bins=120, density=True, alpha=0.4, color='steelblue', label='Real z (data)')
ax.plot(z_grid, p_h, color='crimson', linewidth=2, label='$p_h(z)$ — KDE from G(noise)')
ax.set_xlabel('z')
ax.set_ylabel('Density')
ax.set_title('Step-3: PDF Approximation from Generator Samples (KDE)')
ax.legend()
ax.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig('pdf_approximation.png', dpi=150)
plt.close()

