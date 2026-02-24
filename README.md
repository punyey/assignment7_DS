# Assignment 2 — Learning Probability Density Functions using Data Only

**Course:** Deep Learning  
**Roll No:** 102303567

## Overview

This project uses a **Generative Adversarial Network (GAN)** to learn the unknown probability density function of a transformed random variable — without assuming any parametric form.

## Dataset

- **Source:** [India Air Quality Data — Kaggle](https://www.kaggle.com/datasets/shrutibhargava94/india-air-quality-data)
- **Feature used:** NO₂ concentration (`no2` column)

## Steps

### Step 1 — Data Transformation (`analysis.py`)

Each NO₂ value `x` is transformed to `z` using:

```
z = Tr(x) = x + a_r * sin(b_r * x)
```

With roll number `r = 102303567`:
- `a_r = 0.5 * (r mod 7) = 1.0`
- `b_r = 0.3 * (r mod 5 + 1) = 0.9`

### Step 2 — GAN Training (`gan.py`)

A GAN is trained to learn the distribution of `z` from data samples alone.

| Network | Architecture |
|---|---|
| Generator | Linear(16→128) → LeakyReLU → Linear(128→128) → LeakyReLU → Linear(128→1) |
| Discriminator | Linear(1→128) → LeakyReLU → Linear(128→128) → LeakyReLU → Linear(128→1) → Sigmoid |

- Fake samples: `z_f = G(error)` where `error ~ N(0,1)`
- Real samples: transformed `z` values from data
- Trained for 6000 epochs, batch size 256, Adam optimizer

**Outputs:**
- `gan_loss_curves.png` — Training loss curves
- `gan_distribution.png` — Real vs generated distribution

### Step 3 — PDF Approximation (`gan.py`, continued)

After training, 50,000 samples are drawn from the generator and **Kernel Density Estimation (KDE)** is applied to approximate `p_h(z)`.

**Output:**
- `pdf_approximation.png` — KDE-estimated PDF overlaid on real data histogram

## How to Run

```bash
pip install numpy pandas torch matplotlib scipy
python analysis.py
python gan.py
```

## Output Files

| File | Description |
|---|---|
| `gan_loss_curves.png` | GAN training loss over epochs |
| `gan_distribution.png` | Real z vs generated z_f histogram |
| `pdf_approximation.png` | Approximated PDF p_h(z) via KDE |
