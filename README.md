# RealMixGAN: Accelerating GAN Convergence by Leaking Real Data Distribution into the Latent Space

**IEEE Summer Internship 2025 Project**

## 🎯 Overview

RealMixGAN introduces a novel paradigm shift in Generative Adversarial Networks (GANs) by strategically "leaking" controlled real data portions into the generator's input latent space. This approach significantly accelerates convergence, enhances mode coverage, and produces smoother adversarial losses compared to traditional pure-noise GANs.

### 🏆 Key Achievements
- **52.8% improvement** in Wasserstein distance
- **22.1% reduction** in generator loss
- Enhanced training stability and mode coverage
- Faster convergence with smoother loss trajectories

## 👥 Team

- **Subhadip Malakar** 
- **Ankit Sen** 
- **Arghya Daw** 
- **Sayan Biswas** 

**Mentor:** Dr. Sumanta Ray


text

### Basic Usage

from src.realmixgan import RealMixGAN
from src.training.trainer import train_realmixgan

Initialize the model
model = RealMixGAN()

Train the model
train_realmixgan(model, num_epochs=70)

text

## 🏗️ Architecture

### Standard GAN vs RealMixGAN

| Component | Standard GAN | RealMixGAN |
|-----------|--------------|------------|
| Generator Input | 100-dim | 884-dim (100 + 784) |
| Generator | 100→256→512→1024→784 | 884→256→512→1024→784 |
| Discriminator | 784→1024→512→256→1 | 784→1024→512→256→1 |
| Dropout | None | 20% (Gen), 30% (Disc) |
| Adam Betas | (0.9, 0.999) | (0.5, 0.999) |

### Key Innovation: Real Data Mixing

- **Real-Image Buffer**: Rolling buffer of 1,000 flattened real images
- **Mixing Probability**: 90% chance to use real data mixing
- **Noise Injection**: Gaussian noise (σ = 0.2) added to buffer samples
- **Mixing Ratio**: α = 0.20 for balanced influence

## 📊 Results

### Performance Metrics

| Metric | Standard GAN | RealMixGAN | Improvement |
|--------|--------------|------------|-------------|
| Final Wasserstein Distance | 0.0290 | 0.0137 | **52.8% ↓** |
| Generator Loss (Epoch 70) | 1.3177 | 1.0261 | **22.1% ↓** |
| Discriminator Loss (Epoch 70) | 1.0431 | 1.2033 | - |


text

## 🔬 Technical Details

### Algorithm Overview

1. **Buffer Management**: Maintains rolling buffer of real images with 10% refresh rate
2. **Latent Mixing**: Probabilistic mixing of noise and noisy real data projections
3. **Regularization**: Dropout layers prevent overfitting
4. **Optimization**: Tuned Adam parameters for stable training

### Hyperparameters

- Learning Rate: 2 × 10⁻⁴
- Batch Size: 128
- Mix Probability: 0.90
- Mix Ratio: 0.20
- Noise Scale: 0.2
- Buffer Capacity: 1,000

## 🙏 Acknowledgments

- **IEEE Summer Internship Program 2025**
- **Dr. Sumanta Ray** for mentorship and guidance
- Original GAN paper by Goodfellow et al.
- PyTorch community for the excellent framework

## 📞 Contact

- **Subhadip Malakar** - [subhadipmalakar98@gmail.com]



