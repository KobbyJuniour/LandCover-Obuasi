import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime

def plot_individual_bands(image_array, band_names, save_dir=None):
    """Plots each individual band in grayscale."""
    num_bands = image_array.shape[0]
    ncols = 4
    nrows = int(np.ceil(num_bands / ncols))
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows))
    axes = axes.flatten() if num_bands > 1 else [axes]
    
    for i in range(num_bands):
        band = image_array[i, :, :]
        axes[i].imshow(band, cmap='gray')
        axes[i].set_title(band_names[i])
        axes[i].axis('off')
    
    # Hide unused subplots
    for i in range(num_bands, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('Individual Sentinel-2 Bands', fontsize=16, y=1.00)
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, 'individual_bands.png'), dpi=300, bbox_inches='tight')
        print(f"Saved: individual_bands.png")
    
    plt.show()


def plot_pixel_histograms(image_array, band_names, save_dir=None):
    """Plots the histogram of pixel intensities for each band."""
    plt.figure(figsize=(10, 6))
    for i in range(image_array.shape[0]):
        plt.hist(image_array[i, :, :].ravel(), bins=100, alpha=0.5, label=band_names[i])
    plt.title("Pixel Value Distribution per Band")
    plt.xlabel("Pixel Value")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, 'pixel_histograms.png'), dpi=300, bbox_inches='tight')
        print(f"Saved: pixel_histograms.png")
    
    plt.show()


def plot_class_distribution(label_array, class_mapping, save_dir=None):
    """Plots the class distribution based on pixel counts."""
    unique, counts = np.unique(label_array, return_counts=True)
    vectorized_map = np.vectorize(lambda cls: class_mapping.get(cls, f"Class {cls}"))
    class_labels = vectorized_map(unique)
    
    plt.figure(figsize=(10, 6))
    plt.bar(class_labels, counts, color='skyblue')
    plt.title("Land Cover Class Distribution")
    plt.xlabel("Land Cover Class")
    plt.ylabel("Pixel Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, 'class_distribution.png'), dpi=300, bbox_inches='tight')
        print(f"Saved: class_distribution.png")
    
    plt.show()


def plot_band_correlation(image_array, band_names, save_dir=None):
    """Plots a correlation matrix between bands."""
    # Reshape to (num_pixels, num_bands)
    reshaped = image_array.reshape(image_array.shape[0], -1).T
    df = pd.DataFrame(reshaped, columns=band_names)
    corr = df.corr()
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title("Band Correlation Matrix")
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, 'band_correlation.png'), dpi=300, bbox_inches='tight')
        print(f"Saved: band_correlation.png")
    
    plt.show()


def plot_pixel_distribution_per_class(image_array, labels, class_mapping, band_names, save_dir=None):
    """
    Plots pixel value distributions per class for each band.
    Args:
        image_array (np.ndarray): Shape (B, H, W) raster image (bands first).
        labels (np.ndarray): Shape (H, W) label mask (integer class IDs).
        class_mapping (dict): Mapping {class_id: class_name}.
        band_names (list): Names of the bands in the same order as image_array.
    """
    num_bands = image_array.shape[0]
    unique_classes = np.unique(labels)
    
    plt.figure(figsize=(15, num_bands * 4))
    for b in range(num_bands):
        plt.subplot(num_bands, 1, b + 1)
        for cls in unique_classes:
            mask = labels == cls
            if np.any(mask):
                values = image_array[b, :, :][mask]
                plt.hist(values, bins=50, alpha=0.5, 
                        label=class_mapping.get(cls, f"Class {cls}"), 
                        density=True)
        
        plt.title(f"Pixel Value Distribution - {band_names[b]}")
        plt.xlabel("Pixel Value")
        plt.ylabel("Density")
        plt.legend(loc="upper right")
    
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, 'pixel_distribution_per_class.png'), dpi=300, bbox_inches='tight')
        print(f"Saved: pixel_distribution_per_class.png")
    
    plt.show()


def show_rgb(image_array, bands_indices=(2, 1, 0), save_dir=None):
    """Displays an RGB image from the band stack."""
    rgb = image_array[bands_indices, :, :].transpose(1, 2, 0)  # Convert to (H, W, C)
    rgb = (rgb - np.min(rgb)) / (np.max(rgb) - np.min(rgb))  # normalize
    
    plt.figure(figsize=(8, 8))
    plt.imshow(rgb)
    plt.title("RGB Composite")
    plt.axis("off")
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, 'rgb_composite.png'), dpi=300, bbox_inches='tight')
        print(f"Saved: rgb_composite.png")
    
    plt.show()


def run_all_plots(image_array, labels, band_names, class_mapping, save_dir=None, rgb_bands=(2, 1, 0)):
    """
    Run all EDA plots and save them to the specified directory.
    
    Args:
        image_array (np.ndarray): Shape (B, H, W) - bands first
        labels (np.ndarray): Shape (H, W) - class labels
        band_names (list): List of band names
        class_mapping (dict): Dictionary mapping class IDs to class names
        save_dir (str): Directory to save plots. If None, only displays plots
        rgb_bands (tuple): Indices for RGB composite (default: (2, 1, 0))
    """
    if save_dir:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = os.path.join(save_dir, f"eda_plots_{timestamp}")
        os.makedirs(save_dir, exist_ok=True)
        print(f"\nSaving all plots to: {save_dir}\n")
    
    print("Generating individual band plots...")
    plot_individual_bands(image_array, band_names, save_dir)
    
    print("Generating RGB composite...")
    show_rgb(image_array, rgb_bands, save_dir)
    
    print("Generating pixel histograms...")
    plot_pixel_histograms(image_array, band_names, save_dir)
    
    print("Generating class distribution plot...")
    plot_class_distribution(labels, class_mapping, save_dir)
    
    print("Generating band correlation matrix...")
    plot_band_correlation(image_array, band_names, save_dir)
    
    print("Generating pixel distribution per class...")
    plot_pixel_distribution_per_class(image_array, labels, class_mapping, band_names, save_dir)
    
    if save_dir:
        print(f"\nAll plots saved successfully to: {save_dir}")

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import numpy as np
from typing import Dict
import math

def plot_multi_year_predictions(predictions_dict: Dict[str, np.ndarray], 
                               increment_classes: bool = True,
                               figsize_per_plot: tuple = (4, 3),
                               ncols: int = 3):
    """
    Plot land cover predictions for multiple years in subplots.
    
    Args:
        predictions_dict (dict): Dictionary with years as keys and 2D prediction arrays as values
        increment_classes (bool): If True, increment class values by 1 (for PyTorch 0-indexing)
        figsize_per_plot (tuple): Size of each individual subplot (width, height)
        ncols (int): Number of columns in the subplot grid (default: 3)
    """
    
    # Define custom color codes
    custom_colors = [
        "#1A5BAB",  # Water
        "#358221",  # Trees
        "#FFDB5C",  # Crops
        "#ED022A",  # Built Area
        "#EDE9E4",  # Bare ground
    ]
    
    # Define class labels
    class_labels = [
        "Water",
        "Trees", 
        "Crops",
        "Built Area",
        "Bare Ground"
    ]
    
    # Create colormap
    cmap = ListedColormap(custom_colors)
    
    # Sort years for consistent ordering
    years = sorted(predictions_dict.keys())
    n_years = len(years)
    
    # Calculate grid dimensions
    nrows = math.ceil(n_years / ncols)
    
    # Calculate figure size
    fig_width = ncols * figsize_per_plot[0]
    fig_height = nrows * figsize_per_plot[1]
    
    # Create figure and subplots
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_width, fig_height))
    
    # Handle case where there's only one row or column
    if nrows == 1 and ncols == 1:
        axes = [axes]
    elif nrows == 1 or ncols == 1:
        axes = axes.flatten()
    else:
        axes = axes.flatten()
    
    # Plot each year
    for i, year in enumerate(years):
        predictions = predictions_dict[year]
        
        # Increment classes if needed (PyTorch 0-indexing to 1-indexing)
        if increment_classes:
            predictions_plot = predictions + 1
        else:
            predictions_plot = predictions
        
        # Plot the prediction
        im = axes[i].imshow(predictions_plot, cmap=cmap, vmin=1, vmax=len(custom_colors))
        axes[i].set_title(f'{year}', fontsize=14, fontweight='bold')
        axes[i].axis('off')
    
    # Hide unused subplots
    for i in range(n_years, len(axes)):
        axes[i].axis('off')
    
    # Create legend patches
    legend_patches = [mpatches.Patch(color=color, label=label) 
                     for color, label in zip(custom_colors, class_labels)]
    
    # Add legend to the figure (positioned on the right side)
    fig.legend(handles=legend_patches, 
              loc='center right',
              bbox_to_anchor=(1.02, 0.5),
              fontsize=12,
              frameon=True,
              fancybox=True,
              shadow=True)
    
    # Add main title
    fig.suptitle('Land Cover Predictions by Year', fontsize=16, fontweight='bold', y=0.98)
    
    # Adjust layout to prevent overlap
    plt.tight_layout()
    plt.subplots_adjust(right=0.85)  # Make room for legend
    plt.show()
    
    return fig, axes


def plot_multi_year_predictions_with_stats(predictions_dict: Dict[str, np.ndarray],
                                          pixel_size_m: int = 10,
                                          increment_classes: bool = True,
                                          figsize_per_plot: tuple = (4, 3),
                                          ncols: int = 3,
                                          show_stats: bool = True):
    """
    Plot multi-year predictions with optional area statistics.
    
    Args:
        predictions_dict (dict): Dictionary with years as keys and 2D prediction arrays as values
        pixel_size_m (int): Pixel size in meters for area calculations
        increment_classes (bool): If True, increment class values by 1 (for PyTorch 0-indexing)
        figsize_per_plot (tuple): Size of each individual subplot
        ncols (int): Number of columns in the subplot grid
        show_stats (bool): Whether to print area statistics for each year
    """
    
    # Import the area calculator functions (assuming they're available)
    # from your_area_calculator_module import calculate_lulc_areas_from_array
    
    # Create the plot
    fig, axes = plot_multi_year_predictions(predictions_dict, increment_classes, figsize_per_plot, ncols)
    
    if show_stats:
        print("="*60)
        print("AREA STATISTICS BY YEAR")
        print("="*60)
        
        # Class mapping
        class_mapping = {
            1: "Water",
            2: "Trees", 
            3: "Crops",
            4: "Built Area",
            5: "Bare Ground"
        }
        
        for year in sorted(predictions_dict.keys()):
            predictions_flat = predictions_dict[year].flatten()
            
            # You would call your area calculator here
            print(f"\n--- {year} ---")
            print(f"Total pixels: {len(predictions_flat):,}")
            
            # Get unique values and counts
            if increment_classes:
                adjusted_predictions = predictions_flat + 1
            else:
                adjusted_predictions = predictions_flat
                
            unique, counts = np.unique(adjusted_predictions, return_counts=True)
            total_pixels = len(predictions_flat)
            
            for class_val, count in zip(unique, counts):
                class_name = class_mapping.get(class_val, f"Class_{class_val}")
                percentage = (count / total_pixels) * 100
                area_ha = count * (pixel_size_m * pixel_size_m) / 10000
                print(f"  {class_name}: {count:,} pixels ({percentage:.1f}%) - {area_ha:.2f} ha")
    
    return fig, axes



    
if __name__ == "__main__":
    # Example usage - replace with your actual data
    print("EDA Plotting Script")
    print("=" * 50)
    
    # Sample data creation for demonstration
    # In actual use, load your real data here
    
    # Example: Create sample data
    np.random.seed(42)
    num_bands = 5
    height, width = 200, 300
    
    # Create sample image array (bands, height, width)
    image_array = np.random.rand(num_bands, height, width) * 10000
    
    # Create sample labels
    labels = np.random.choice([0, 1, 2, 3, 4], size=(height, width))
    
    # Define band names
    band_names = ['B2_Blue', 'B3_Green', 'B4_Red', 'B8_NIR', 'B11_SWIR']
    
    # Define class mapping
    class_mapping = {
        0: "Water",
        1: "Trees",
        2: "Crops",
        3: "Built Area",
        4: "Bare Ground"
    }
    
    # Run all plots and save to directory
    save_directory = "eda_results"  # Change this to your desired directory
    
    print("\nRunning all EDA plots...")
    print(f"Image shape: {image_array.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Number of bands: {len(band_names)}")
    print(f"Number of classes: {len(class_mapping)}")
    print()
    
    run_all_plots(
        image_array=image_array,
        labels=labels,
        band_names=band_names,
        class_mapping=class_mapping,
        save_dir=save_directory,
        rgb_bands=(2, 1, 0)  # Red, Green, Blue indices
    )
    
    print("\n" + "=" * 50)
    print("EDA plotting completed!")