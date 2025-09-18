"""Utility functions for visualization and debugging."""

import numpy as np
import matplotlib.pyplot as plt


def show_rgb_depth(rgb: np.ndarray, depth: np.ndarray) -> None:
    """Display RGB and depth images side by side.
    
    Args:
        rgb: RGB image array
        depth: Depth image array
    """
    plt.subplot(1, 2, 1)
    plt.imshow(rgb)
    plt.title("RGB")
    plt.axis("off")
    
    plt.subplot(1, 2, 2)
    plt.imshow(depth, cmap="jet")
    plt.title("Depth")
    plt.axis("off")
    plt.show() 