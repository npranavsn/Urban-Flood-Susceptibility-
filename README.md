# Bengaluru Flood Landscapes: K-Means vs Bisecting K-Means
 
Unsupervised clustering of Bengaluru into flood-landscape groups from satellite embeddings, terrain and rainfall, comparing **K-Means** and **Bisecting K-Means**. Flood maps are never used to fit the clusters or choose *k*; they are only used afterwards to check whether the groups relate to where flooding occurred.
 
## Pipeline
 
| Step | File | What it does |
|---|---|---|
| 1 | `gee_export.js` | Google Earth Engine script that builds one multi-band GeoTIFF (EPSG:32643, 30 m) |
| 2 | `cluster_pipeline.py` | Spatially blocked sampling, clustering, metrics, GeoTIFF maps and figures |
 
**Data sources (all in Earth Engine):** AlphaEarth annual embeddings (64 bands), SRTM elevation and slope, HydroSHEDS flow accumulation, CHIRPS rainfall (event and antecedent), Sentinel-1 flood mapping for two events (4-5 Sep 2022, 18-19 May 2025), JRC permanent water, Dynamic World and Landsat 8 (used only to describe clusters afterwards).
 
**Clustering inputs:** A00-A63, elevation, slope, log1p(flow accumulation), event rainfall and antecedent rainfall.
 
## Quick start
 
```bash
pip install numpy pandas scikit-learn rasterio matplotlib scipy
```
 
1. Paste `gee_export.js` into the [Earth Engine Code Editor](https://code.earthengine.google.com). Set `USE_GAUL_DISTRICT = true` (or upload your own boundary and set `USE_BOUNDARY_ASSET = true`). Run it, check the Sentinel-1 scene counts in the Console, and start the export from the Tasks tab.
2. Download the `.tif` from your Google Drive folder `GEE_Assignment16`.
3. Run the clustering:
```bash
python cluster_pipeline.py --tif bengaluru_flood_stack_2022.tif --out results
# force the same k for both methods
python cluster_pipeline.py --tif bengaluru_flood_stack_2022.tif --out results_k4 --k 4
```
 
If Earth Engine split the export into tiles, pass a wildcard: `--tif "bengaluru_flood_stack_2022*.tif"`.
 
| Option | Default | Meaning |
|---|---|---|
| `--tif` | required | One or more GeoTIFFs (globs allowed) |
| `--out` | `results` | Output folder |
| `--k` | best validation silhouette | Force the same final k for both methods |
| `--kmin`, `--kmax` | 2, 8 | Range of k evaluated |
| `--n-sample` | 90000 | Spatial samples (70/15/15 train/val/test) |
| `--block-px` | 67 | Spatial block size in pixels (about 2 km) |
| `--seed` | 42 | Random seed |
 
## Method
 
- **Spatial block split:** about 2 km blocks are assigned to train, validation or test (70/15/15), so test areas are geographically separate from training areas.
- **Scaling:** `StandardScaler` fitted on training samples only; both methods use the same samples.
- **Metrics:** silhouette, within-cluster SSE, cluster-size balance (normalised entropy), stability (mean pairwise ARI over 8 refits on random 80% subsets), and post-hoc flood association (eta-squared and flood-rate spread).
- **Outputs are comparable:** classes are renumbered 1..k by mean elevation (1 = lowest), so both maps share the same legend.
## Outputs (in the `--out` folder)
 
- `kmeans_k*.tif`, `bisecting_kmeans_k*.tif`: class maps (uint8, 255 = NoData, EPSG:32643, 30 m)
- `metrics_by_k.csv`, `final_comparison.csv`, `cluster_profiles_final.csv`, `run_facts.json`
- `fig1` to `fig5`: silhouette comparison, other metrics, Bisecting split diagram, flood rate per cluster, cluster maps
## Results from my run
 
Both methods tied at the silhouette-best k=2, so I also compared them at a fixed k=4.
 
| | k=2 (K-Means and Bisecting identical) | k=4 K-Means |
|---|---|---|
| Silhouette (val / test) | 0.239 / 0.22 | 0.190 / 0.192 |
| Stability (ARI) | 0.997 | 0.989 |
| Cluster balance | 0.993 | 0.810 |
| Flood eta-squared (test) | 0.017 | 0.192 |
| Flood-rate spread | 2.1 pp | 24.0 pp |
 
- Silhouette favours k=2, but that split says almost nothing about flooding. At k=4, K-Means isolates a small low-lying group where **24.0% of pixels flooded**, against a city-wide rate of about 1%.
- At k=4, Bisecting K-Means separates flood risk much less (its most flood-prone class is 2.8%), and its classes are more fragmented on the map.
- Silhouette scores below about 0.25 mean the groups overlap; the clusters are stable and reproducible but not sharply separated.
## Limitations
 
- CHIRPS (about 5 km) and HydroSHEDS (about 900 m) are resampled to 30 m, which adds no real information.
- Sentinel-1 flood masks are conservative in dense urban areas (radar shadow, layover, buildings), so flood fractions understate true urban flooding.
- Only two flood events are mapped; the May 2025 event is pre-monsoon.
- The study area is a GAUL district or a bounding box unless you upload an official city boundary.
- Flood fractions are a post-hoc check, not ground truth.
## Repository layout
 
```
gee_export.js          Earth Engine export script
cluster_pipeline.py    clustering, metrics, maps and figures
README.md
```
 
Do not commit large GeoTIFFs; add `*.tif` and `results*/` to `.gitignore`.
 
