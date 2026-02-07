import ee
import torch
import logging
import os 
import rasterio
import numpy as np
import torch
import networkx as nx
from torch_geometric.data import Data
from pathlib import Path
import argparse

# configuring logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

class Preprocessor:
    def __init__(self, roi=None, nan_threshold: float = 0.3):
        """
        Preprocessor for Sentinel-2 and feature cleaning.
        
        Args:
            roi (ee.Geometry): Region of interest.
            nan_threshold (float): Max allowed NaN ratio per feature for cleaning.
        """
        self.roi = roi
        self.nan_threshold = nan_threshold
        

    # -------------------------------
    # Earth Engine Preprocessing
    # -------------------------------
    def mask_s2_clouds_combined(self, image=None):
        """Robust cloud/shadow mask using QA60 + SCL bands."""
        qa = image.select('QA60')
        cloud_bit_mask = 1 << 10
        cirrus_bit_mask = 1 << 11
        qa_mask = (
            qa.bitwiseAnd(cloud_bit_mask).eq(0)
            .And(qa.bitwiseAnd(cirrus_bit_mask).eq(0))
        )

        scl = image.select('SCL')
        scl_mask = scl.neq(3)   # cloud shadow
        scl_mask = scl_mask.And(scl.neq(8))   # medium cloud
        scl_mask = scl_mask.And(scl.neq(9))   # high cloud
        scl_mask = scl_mask.And(scl.neq(10))  # cirrus
        scl_mask = scl_mask.And(scl.neq(11))  # snow/ice

        combined_mask = qa_mask.And(scl_mask)
        return image.updateMask(combined_mask).divide(10000)

    
    def add_indices_to_tif(self, input_tif: str, output_tif: str, band_map: dict):
        """
        Adds NDVI, EVI, SAVI, NDWI, NDBI, BSI to an existing TIFF file.
    
        Args:
            input_tif (str): Path to input GeoTIFF.
            output_tif (str): Path to save output GeoTIFF.
            band_map (dict): Mapping of Sentinel-2 band names to band indices in tif.
                             Example: {"B2":1, "B3":2, "B4":3, "B8":4, "B11":5, "B12":6}
        """
        logger.info("Opening %s", input_tif)
        
        with rasterio.open(input_tif) as src:
            meta = src.meta.copy()
            
            # read original bands
            logger.debug("Reading base bands")
            blue  = src.read(band_map["B2"]).astype("float32")
            green = src.read(band_map["B3"]).astype("float32")
            red   = src.read(band_map["B4"]).astype("float32")
            nir   = src.read(band_map["B8"]).astype("float32")
            swir  = src.read(band_map["B11"]).astype("float32")
            swir2 = src.read(band_map["B12"]).astype("float32")
    
            # Avoid division by zero
            def safe_div(a, b):
                return np.where(b == 0, 0, a / b)
    
            # Compute indices
            ndvi = safe_div(nir - red, nir + red)
            evi  = 2.5 * safe_div((nir - red), (nir + 6*red - 7.5*blue + 1))
            savi = 1.5 * safe_div((nir - red), (nir + red + 0.5))
            ndwi = safe_div(green - nir, green + nir)
            ndbi = safe_div(swir - nir, swir + nir)
            bsi  = safe_div((red + swir) - (nir + blue), (red + swir) + (nir + blue))
    
            # Stack original + new bands
            all_bands = [
                src.read(i) for i in range(1, src.count + 1)  # original
            ] + [ndvi, evi, savi, ndwi, ndbi, bsi]
    
            all_bands = np.stack(all_bands)
    
            # Update metadata
            meta.update(count=all_bands.shape[0], dtype="float32")
    
            # Write to new file
            with rasterio.open(output_tif, "w", **meta) as dst:
                for i in range(all_bands.shape[0]):
                    dst.write(all_bands[i].astype("float32"), i + 1)
    
        logger.info("Finished saving indices to %s", output_tif)


class GraphDataBuilder:
    """
    Prepare PyTorch-Geometric Data object from raster features & labels.

    Steps:
      1. Normalize bands & flatten spatial dims
      2. Mask out NoData pixels
      3. Build 4-neighbour grid graph
      4. Create stratified train/val/test masks
    """

    def __init__(self, nodata_value=0, use_bands=None,
                 train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42):
        self.nodata_value = nodata_value
        self.use_bands = use_bands
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed

    # -------------------------------
    # Public interface
    # -------------------------------
    def build(self, img, label_img=None, add_mask = True, verbose=True):
        """
        Complete pipeline → returns PyG Data object.
        """
        features, labels, valid_mask, H, W = self._prepare_features_labels(img, label_img)
        edge_index = self._build_edges(valid_mask, H, W)

        tr_mask = val_mask = te_mask = None
        if add_mask: 
            tr_mask, val_mask, te_mask = self._create_stratified_masks(labels, verbose)            

        data_dict = {
            "x": features,
            "edge_index": edge_index
        }
    
        if labels is not None:
            data_dict["y"] = labels
            if add_mask:
                data_dict.update(
                    train_mask=tr_mask,
                    val_mask=val_mask,
                    test_mask=te_mask
                )
        
        return Data(**data_dict)
        

    # -------------------------------
    # Internal helpers
    # -------------------------------
    def _prepare_features_labels(self, img, label_img):
        """Normalize & flatten raster features; return valid pixels only."""
        # Ensure image shape is (C, H, W)
        assert img.ndim == 3, f"Expected (C,H,W), got {img.shape}"
        C, H, W = img.shape

        bands_data = np.moveaxis(img, 0, -1)  # (H, W, C)
        if self.use_bands is not None:
            bands_data = bands_data[..., self.use_bands]

        features = bands_data.reshape(-1, bands_data.shape[-1])  # (H*W, C)

        if label_img is None:
            # Inference: use all pixels 
            valid_mask = np.ones(features.shape[0], dtype=bool)
            f_valid = (features - features.mean(0)) / (features.std(0) + 1e-8)
            features_t = torch.tensor(f_valid, dtype=torch.float)
            labels_t = None
        else:
            labels = label_img.flatten()
 
            valid_mask = labels != self.nodata_value
            f_valid = features[valid_mask]
            f_valid = (f_valid - f_valid.mean(0)) / (f_valid.std(0) + 1e-8)

            features_t = torch.tensor(f_valid, dtype=torch.float)
            labels_t = torch.tensor(labels[valid_mask] - 1, dtype=torch.long)

        return features_t, labels_t, valid_mask, H, W
        

    def _build_edges(self, valid_mask, height, width):
        """Return edge_index for 4-neighbour valid pixels."""
        G = nx.grid_2d_graph(height, width)
        mapping = {(i, j): i * width + j for i in range(height) for j in range(width)}
        G = nx.relabel_nodes(G, mapping)

        valid_idx = np.where(valid_mask)[0]
        valid_set = set(valid_idx)
        edges = [(u, v) for u, v in G.edges() if u in valid_set and v in valid_set]

        # Reindex to contiguous node ids
        idx_map = {old: new for new, old in enumerate(valid_idx)}
        edges = [(idx_map[u], idx_map[v]) for u, v in edges]

        return torch.tensor(edges, dtype=torch.long).t().contiguous()

    def _create_stratified_masks(self, labels, verbose=True):
        """Split valid nodes into train/val/test preserving class balance."""
        np.random.seed(self.seed)
        y = labels.cpu().numpy()
        n = len(y)

        train_m = np.zeros(n, bool)
        val_m = np.zeros(n, bool)
        test_m = np.zeros(n, bool)

        for cls in np.unique(y):
            idx = np.where(y == cls)[0]
            np.random.shuffle(idx)

            n_train = int(len(idx) * self.train_ratio)
            n_val = int(len(idx) * self.val_ratio)

            train_m[idx[:n_train]] = True
            val_m[idx[n_train:n_train + n_val]] = True
            test_m[idx[n_train + n_val:]] = True

        if verbose:
            print("\n=== Class distribution per split ===")
            for cls in np.unique(y):
                print(
                    f"Class {cls+1}: "
                    f"train={train_m[y==cls].sum()}, "
                    f"val={val_m[y==cls].sum()}, "
                    f"test={test_m[y==cls].sum()}"
                )
            print("===================================\n")

        return (
            torch.tensor(train_m, dtype=torch.bool),
            torch.tensor(val_m, dtype=torch.bool),
            torch.tensor(test_m, dtype=torch.bool),
        )

    
def main(tif_paths, band_map=None, out_dir="runs", label_path=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)

    pre = Preprocessor()
    gb = GraphDataBuilder()

    # figure out next run number
    existing = [p for p in out_dir.glob("run_*")]
    if existing:
        nums = [int(p.name.split("_")[1]) for p in existing if "_" in p.name]
        run_id = max(nums) + 1
    else:
        run_id = 1
    run_name = f"run_{run_id}"
    run_dir = out_dir / run_name
    run_dir.mkdir()

    logger.info("Starting preprocessing run: %s", run_name)

    for tif in tif_paths:
        tif_path = Path(tif)
        logger.info("Processing %s", tif_path)

        out_tif = run_dir / f"{tif_path.stem}_features.tif"
        pre.add_indices_to_tif(str(tif_path), str(out_tif), band_map)

        # (Load labels here)
        with rasterio.open(out_tif) as ds:
            img = ds.read()

        logger.info("Finished %s -> saved %s", tif_path.name, out_tif)

    logger.info("Completed run %s; outputs in %s", run_name, run_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess tif(s) and optionally build graph data.")
    parser.add_argument("tifs", nargs="+", help="Path(s) to GeoTIFF file(s).")
    parser.add_argument("--out", default="runs", help="Output directory for runs.")
    parser.add_argument("--labels", help="Path to label raster (optional).")
    args = parser.parse_args()

    band_map = {"B2":1, "B3":2, "B4":3, "B8":4, "B11":5, "B12":6}
    main(args.tifs, band_map=band_map, out_dir=args.out, label_path=args.labels)
