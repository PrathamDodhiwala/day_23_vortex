# VORTEX — Day 23 / 60

A premium dark-mode 3D point cloud analytics Streamlit application featuring a large interactive 3D viewport, DBSCAN clustering, nearest-neighbour distances, geometry inspection, and export.

## Run (Windows PowerShell)

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Keep the `.streamlit/config.toml` file; it configures the dark theme and requests automatic browser launch.

## Workspaces
- Spatial Observatory: full interactive 3D scan, colour mapping, diagnostics, cluster composition.
- Cluster Analysis: DBSCAN segmentation, cluster registry, nearest-neighbour distance histogram.
- Geometry Lab: centroid, axis-aligned bounding box, coordinate distributions.
- Data & Export: CSV upload, scored point cloud CSV and JSON analysis report.

## Dataset
Select a synthetic 3D scan or upload a CSV with `x`, `y`, `z` columns. At least 15 valid rows are required and up to 15,000 points are supported. The synthetic demo is not real LiDAR data. Cluster labels and outliers are exploratory, not ground-truth object classifications.

## Technical details
DBSCAN and nearest-neighbour distances are calculated after standardizing X/Y/Z with `StandardScaler`. The 3D viewport uses Plotly WebGL. A bounding box diagonal is reported in original coordinate units.
