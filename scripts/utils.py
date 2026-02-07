import numpy as np
from typing import Dict, Union
import ee
from rasterio.plot import show
import rasterio


def load_raster_data(raster_path):
    
    with rasterio.open(raster_path) as src:
        img = src.read()  # (bands, height, width)
        transform = src.transform
        height, width = src.height, src.width
        
    return img, height, width 


def get_sentinel_composite(
    roi,
    start_date="2020-01-01",
    end_date="2023-12-31",
    cloud_pct=20,
    mask_func=None,
    reducer="median",
    clip_to_roi=True
):
    """
    Return a Sentinel-2 surface reflectance composite for a region.

    Parameters
    ----------
    roi : ee.Geometry
        Region of interest.
    start_date : str
        Start of date range (YYYY-MM-DD).
    end_date : str
        End of date range (YYYY-MM-DD).
    cloud_pct : float
        Maximum CLOUDY_PIXEL_PERCENTAGE to accept.
    mask_func : callable, optional
        Cloud/shadow mask function. Defaults to None (no masking).
    reducer : {"median","mean","mosaic"}, optional
        Reducer for final composite.

    Returns
    -------
    ee.Image
        Sentinel-2 composite image.
    """
    coll = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_pct))
    )

    if coll.size().getInfo() == 0:      # <-- check before building composite
        return None
    
    if mask_func:
        coll = coll.map(mask_func)

    # Select bands (e.g., Blue, Green, Red, NIR)
    bands = ['B2', 'B3', 'B4', 'B8', 'B11','B12']
    coll = coll.select(bands)

    if reducer == "median":
        img = coll.median()
    elif reducer == "mean":
        img = coll.mean()
    elif reducer == "mosaic":
        img = coll.mosaic()
    else:
        raise ValueError(f"Unknown reducer: {reducer}")

    if clip_to_roi:
        img = img.clip(roi)

    return img


def get_esri_lulc(year: int,
                  roi: ee.Geometry,
                  merge_rare: bool = True) -> ee.Image:
    """
    Load and optionally simplify the ESRI Global LULC 10 m product.

    Args:
        year (int): Year to extract (e.g., 2020).
        roi (ee.Geometry): Region of interest to clip.
        merge_rare (bool): If True, merges Flooded Veg with Water and masks Snow/Ice + Clouds.

    Returns:
        ee.Image: Landcover image with remapped classes.
    """
    # --- Load and clip for selected year ---
    esri_lulc = (
        ee.ImageCollection("projects/sat-io/open-datasets/landcover/ESRI_Global-LULC_10m_TS")
        .filterDate(f"{year}-01-01", f"{year}-12-31")
        .mosaic()
        .clip(roi)
    )

    # --- ESRI's official mapping ---
    remap_from = [1, 2, 4, 5, 7, 8, 9, 10, 11]
    remap_to   = [1, 2, 3, 4, 5, 6, 7, 8, 4]
    lulc = esri_lulc.remap(remap_from, remap_to).rename("landcover")

    if merge_rare:
        # Merge Flooded Vegetation (3) → Water (1)
        lulc = lulc.where(lulc.eq(3), 1)

        # Mask Snow/Ice (7) and Clouds (8)
        lulc = lulc.updateMask(lulc.neq(7)).updateMask(lulc.neq(8))

        # Re-index after merging: [1,2,4,5,6,9] → [1,2,3,4,5,6]
        lulc = lulc.remap(
            [1, 2, 4, 5, 6],
            [1, 2, 3, 4, 5]
        )

    return lulc


def calculate_lulc_areas_from_array(predictions: np.ndarray, 
                                   pixel_size_m: int = 10,
                                   increment_classes: bool = True) -> Dict[str, Union[int, float]]:
    """
    Calculate the area covered by each land use/land cover class from a numpy array.
    
    Args:
        predictions (np.ndarray): 1D numpy array with land cover class predictions (0-indexed from PyTorch)
        pixel_size_m (int): Pixel size in meters (default: 10m for 10m resolution)
        increment_classes (bool): If True, increment class values by 1 (for PyTorch 0-indexing)
        
    Returns:
        dict: Dictionary with class values as keys and areas in hectares as values
    """
    
    # Increment class values if coming from PyTorch (0-indexed to 1-indexed)
    if increment_classes:
        predictions_adjusted = predictions + 1
    else:
        predictions_adjusted = predictions
    
    # Get unique classes and their counts
    unique_classes, counts = np.unique(predictions_adjusted, return_counts=True)
    
    # Calculate area per pixel in hectares (e.g., 10m x 10m = 100 m² = 0.01 hectares)
    area_per_pixel_ha = (pixel_size_m * pixel_size_m) / 10000  # Convert m² to hectares
    
    # Calculate areas for each class
    class_areas = {}
    total_pixels = len(predictions)
    total_area = total_pixels * area_per_pixel_ha
    
    for class_value, pixel_count in zip(unique_classes, counts):
        area_ha = pixel_count * area_per_pixel_ha
        class_areas[int(class_value)] = area_ha
    
    # Add total area and total pixels to results
    class_areas['total_area_ha'] = total_area
    class_areas['total_pixels'] = total_pixels
    
    return class_areas
    

def calculate_lulc_areas_with_labels_from_array(predictions: np.ndarray,
                                               pixel_size_m: int = 10,
                                               increment_classes: bool = True,
                                               class_mapping: Dict[int, str] = None) -> Dict[str, Dict[str, float]]:
    """
    Calculate areas with human-readable class labels from a numpy array.
    
    Args:
        predictions (np.ndarray): 1D numpy array with land cover class predictions (0-indexed from PyTorch)
        pixel_size_m (int): Pixel size in meters (default: 10m)
        increment_classes (bool): If True, increment class values by 1 (for PyTorch 0-indexing)
        class_mapping (dict): Optional mapping of class values to labels
        
    Returns:
        dict: Dictionary with class labels and their areas, percentages, etc.
    """
    
    # Default class mapping for PyTorch predictions (after incrementing: 1-5)
    if class_mapping is None:
        class_mapping = {
            1: "Water",
            2: "Trees", 
            3: "Crops",
            4: "Built Area",
            5: "Bareground"
        }
    
    # Calculate basic areas
    class_areas = calculate_lulc_areas_from_array(predictions, pixel_size_m, increment_classes)
    
    # Remove metadata from class_areas for processing
    total_area = class_areas.pop('total_area_ha')
    total_pixels = class_areas.pop('total_pixels')
    
    # Create labeled results
    labeled_results = {}
    
    for class_value, area in class_areas.items():
        label = class_mapping.get(class_value, f"Unknown_Class_{class_value}")
        labeled_results[label] = {
            'class_value': class_value,
            'area_hectares': area,
            'area_km2': area / 100,  # Convert hectares to km²
            'area_m2': area * 10000,  # Convert hectares to m²
            'pixel_count': int(area / ((pixel_size_m * pixel_size_m) / 10000)),
            'percentage': (area / total_area * 100) if total_area > 0 else 0
        }
    
    # Add summary statistics
    labeled_results['summary'] = {
        'total_area_hectares': total_area,
        'total_area_km2': total_area / 100,
        'total_area_m2': total_area * 10000,
        'total_pixels': total_pixels,
        'pixel_size_m': pixel_size_m,
        'number_of_classes': len(class_areas),
        'unique_classes': list(class_areas.keys())
    }
    
    return labeled_results


def print_lulc_summary(predictions: np.ndarray, 
                      pixel_size_m: int = 10,
                      increment_classes: bool = True,
                      class_mapping: Dict[int, str] = None) -> Dict:
    """
    Print a formatted summary of land cover areas and return the results.
    
    Args:
        predictions (np.ndarray): 1D numpy array with land cover class predictions (0-indexed from PyTorch)
        pixel_size_m (int): Pixel size in meters
        increment_classes (bool): If True, increment class values by 1 (for PyTorch 0-indexing)
        class_mapping (dict): Optional mapping of class values to labels
        
    Returns:
        dict: Complete analysis results
    """
    
    # Get unique values for initial overview (before incrementing)
    unique_values = np.unique(predictions)
    adjusted_values = unique_values + 1 if increment_classes else unique_values
    
    print(f"Array shape: {predictions.shape}")
    print(f"Original unique class values (PyTorch): {unique_values}")
    print(f"Adjusted unique class values: {adjusted_values}")
    print(f"Pixel resolution: {pixel_size_m}m x {pixel_size_m}m")
    print("=" * 60)
    
    # Calculate detailed areas
    results = calculate_lulc_areas_with_labels_from_array(predictions, pixel_size_m, increment_classes, class_mapping)
    
    # Print results
    print("Land Cover Area Analysis")
    print("=" * 60)
    
    for class_name, data in results.items():
        if class_name != 'summary':
            print(f"{class_name} (Class {data['class_value']}):")
            print(f"  Area: {data['area_hectares']:.2f} ha | {data['area_km2']:.4f} km² | {data['area_m2']:,.0f} m²")
            print(f"  Pixels: {data['pixel_count']:,} ({data['percentage']:.2f}% of total)")
            print()
    
    # Print summary
    summary = results['summary']
    print("SUMMARY")
    print("-" * 30)
    print(f"Total Area: {summary['total_area_hectares']:.2f} ha ({summary['total_area_km2']:.4f} km²)")
    print(f"Total Pixels: {summary['total_pixels']:,}")
    print(f"Number of Classes: {summary['number_of_classes']}")
    print(f"Classes Present: {summary['unique_classes']}")
    
    return results

def plot_class_distribution(labels, train_mask, val_mask, test_mask, class_names=None):
    """
    Plot per-class distribution across train, val, and test splits.

    Args:
        labels (torch.Tensor): Node labels, shape [N]
        train_mask, val_mask, test_mask (torch.BoolTensor): Masks of shape [N]
        class_names (list, optional): Names of classes. Defaults to numeric labels.
    """
    labels = labels.cpu().numpy()
    classes = np.unique(labels)
    if class_names is None:
        class_names = [f"Class {c}" for c in classes]

    train_counts, val_counts, test_counts = [], [], []
    for cls in classes:
        train_counts.append(np.sum(train_mask.cpu().numpy() & (labels == cls)))
        val_counts.append(np.sum(val_mask.cpu().numpy() & (labels == cls)))
        test_counts.append(np.sum(test_mask.cpu().numpy() & (labels == cls)))

    x = np.arange(len(classes))
    width = 0.25

    plt.figure(figsize=(10, 6))
    plt.bar(x - width, train_counts, width, label="Train")
    plt.bar(x, val_counts, width, label="Val")
    plt.bar(x + width, test_counts, width, label="Test")

    plt.xticks(x, class_names, rotation=45)
    plt.xlabel("Classes")
    plt.ylabel("Number of Samples")
    plt.title("Per-class Distribution Across Train/Val/Test Splits")
    plt.legend()
    plt.tight_layout()
    plt.show()
