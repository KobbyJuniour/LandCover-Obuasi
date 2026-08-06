# Multi-Temporal Spatial GCN-Based Urban Land-Cover Classification

## Overview

This repository contains the implementation and supporting materials for the manuscript:

> **Multi-Temporal Spatial GCN-Based Urban Land-Cover Classification Using Multispectral Sentinel-2 Imagery: A Case Study of Obuasi, Ghana**

The study presents a lightweight **Graph Convolutional Network (GCN)** framework for multi-temporal land-cover classification using Sentinel-2 imagery. The proposed model combines graph-based spatial representation with a **hybrid weighted Cross-Entropy–Focal Loss** to improve minority-class discrimination while maintaining computational efficiency.

The framework classifies annual Sentinel-2 image composites independently and performs land-cover change analysis through post-classification comparison.

## Repository Structure

```text
├── data/
├── preprocessing/
├── models/
├── training/
├── notebooks/
├── figures/
├── results/
├── requirements.txt
├── environment.yml
├── LICENSE
└── README.md
```

## Dataset

The study uses **Copernicus Sentinel-2 Level-2A** imagery covering **Obuasi Municipality, Ghana (2018–2025)**.

### Features

- B2, B3, B4, B8, B11, B12
- NDVI, EVI, SAVI, NDWI, NDBI, NSI

### Land-Cover Classes

- Water Bodies
- Trees
- Crops
- Built-up Areas
- Bare Ground

## Workflow

1. Sentinel-2 acquisition
2. Image preprocessing
3. Spectral index generation
4. Object-based graph construction
5. GCN training
6. Hybrid CE–Focal Loss optimization
7. Land-cover classification
8. Multi-temporal change analysis

## Requirements

- Python 3.10+
- PyTorch
- PyTorch Geometric
- NumPy
- Pandas
- Scikit-learn
- Rasterio
- GDAL
- GeoPandas
- NetworkX
- Matplotlib

Install:

```bash
pip install -r requirements.txt
```

or

```bash
conda env create -f environment.yml
```

## Reproducing the Results

1. Download the Sentinel-2 imagery.
2. Run the preprocessing scripts.
3. Generate graph representations.
4. Train the GCN model.
5. Evaluate using the independent test set.
6. Compare the outputs with the reported results.

## Experimental Configuration

- Model: Two-layer Graph Convolutional Network (GCN)
- Graph: Object-based, 8-neighbour adjacency
- Optimizer: Adam
- Loss: Hybrid Weighted Cross-Entropy + Focal Loss

## Reported Performance

| Metric | Value |
|--------|------:|
| Overall Accuracy | **92.6%** |
| Macro-F1 | **0.924** |

## Code and Data Availability

This repository contains the implementation used in the accompanying manuscript, including preprocessing, graph construction, model training, evaluation, and inference scripts.

## Citation

If you use this repository, please cite the accompanying journal article.

## License

MIT License.

## Contact

**Author:** Emmanuel Botchway

**Email:** emmanuel.botchway@uenr.edu.gh
