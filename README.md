# RealMixGAN: Accelerating GAN Convergence by Leaking Real Data Distribution into the Latent Space

**IEEE Summer Internship 2025 Project**

---

## 🎯 Overview

**RealMixGAN** introduces a paradigm shift in Generative Adversarial Networks (GANs) by strategically *“leaking”* controlled portions of real data into the generator’s latent space.  
This approach significantly:

- Accelerates convergence  
- Enhances mode coverage  
- Produces smoother adversarial loss curves compared to traditional noise-only GANs  

---

## 🏆 Key Achievements

- **52.8% improvement** in Wasserstein distance  
- **22.1% reduction** in generator loss  
- Enhanced training stability and diversity in generated outputs  
- Faster convergence with smoother loss trajectories  

---

## 👥 Team

- **Subhadip Malakar**  
- **Ankit Sen**  
- **Arghya Daw**  
- **Sayan Biswas**  

**Mentor:** *Dr. Sumanta Ray*  

---

## 🚀 Basic Usage

```python
from src.realmixgan import RealMixGAN
from src.training.trainer import train_realmixgan

# Initialize the model
model = RealMixGAN()

# Train the model
train_realmixgan(model, num_epochs=70)
````

---

## 🏗️ Architecture

### Standard GAN vs RealMixGAN

| Component       | Standard GAN         | RealMixGAN            |
| --------------- | -------------------- | --------------------- |
| Generator Input | 100-dim              | 884-dim (100 + 784)   |
| Generator       | 100→256→512→1024→784 | 884→256→512→1024→784  |
| Discriminator   | 784→1024→512→256→1   | 784→1024→512→256→1    |
| Dropout         | None                 | 20% (Gen), 30% (Disc) |
| Adam Betas      | (0.9, 0.999)         | (0.5, 0.999)          |

### 🔑 Key Innovation: Real Data Mixing

* **Real-Image Buffer**: Rolling buffer of 1,000 flattened real images
* **Mixing Probability**: 90% chance of mixing real data into latent space
* **Noise Injection**: Gaussian noise (σ = 0.2) applied to buffer samples
* **Mixing Ratio (α)**: 0.20 → ensures balanced real–noise influence

---

## 📊 Results

### Performance Metrics

| Metric                    | Standard GAN | RealMixGAN | Improvement |
| ------------------------- | ------------ | ---------- | ----------- |
| Final Wasserstein Dist.   | 0.0290       | 0.0137     | **52.8% ↓** |
| Generator Loss (Epoch 70) | 1.3177       | 1.0261     | **22.1% ↓** |
| Discriminator Loss (70)   | 1.0431       | 1.2033     | –           |

---

## 🔬 Technical Details

### Algorithm Workflow

1. **Buffer Management** → Rolling buffer with 10% refresh rate
2. **Latent Mixing** → Probabilistic mixing of noise + noisy real projections
3. **Regularization** → Dropout layers for both generator & discriminator
4. **Optimization** → Adam with tuned betas for stable adversarial training

### Hyperparameters

* Learning Rate: `2 × 10⁻⁴`
* Batch Size: `128`
* Mix Probability: `0.90`
* Mix Ratio: `0.20`
* Noise Scale: `0.2`
* Buffer Capacity: `1000`

---

## 🙏 Acknowledgments

* **IEEE Summer Internship Program 2025**
* **Dr. Sumanta Ray** for mentorship and guidance
* *Original GAN paper by Goodfellow et al.*
* **PyTorch** community for the framework support

---

## 📞 Contact

* **Subhadip Malakar**
  📧 [subhadipmalakar98@gmail.com]

