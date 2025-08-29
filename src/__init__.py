"""
RealMixGAN: Accelerating GAN Convergence by Leaking Real Data Distribution into the Latent Space

A novel GAN architecture that integrates real data samples into the generator's latent input
to achieve faster convergence and better mode coverage.

Authors: Subhadip Malakar, Ankit Sen, Arghya Daw, Sayan Biswas
Mentor: Dr. Sumanta Ray
IEEE Summer Internship 2025
"""

__version__ = "1.0.0"
__author__ = "Subhadip Malakar, Ankit Sen, Arghya Daw, Sayan Biswas"
__email__ = "subhadipmalakar98@gmail.com"
__license__ = "MIT"
__status__ = "Development"

# Main classes for easy import
from .realmixgan import RealMixGAN, StandardGAN

# Model components
from .models import Generator, ImprovedGenerator, Discriminator

# Training utilities
from .training import train_standard_gan, train_improved_gan

# Visualization and metrics
from .utils.visualization import create_comprehensive_visualization, create_detailed_metrics_visualization
from .utils.metrics import calculate_metrics_summary, print_performance_summary

__all__ = [
    # Main classes
    'RealMixGAN',
    'StandardGAN',
    
    # Model components
    'Generator',
    'ImprovedGenerator', 
    'Discriminator',
    
    # Training functions
    'train_standard_gan',
    'train_improved_gan',
    
    # Visualization
    'create_comprehensive_visualization',
    'create_detailed_metrics_visualization',
    
    # Metrics
    'calculate_metrics_summary',
    'print_performance_summary'
]
