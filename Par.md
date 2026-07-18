
```

### cube_XYZI.xyz

约 6.0 万点，坐标跨度约 `64.25 x 64.66 x 49.88`，规则立方体一般对应 3 个主产状组，推荐候选范围 2-4：

```powershell
# 
python main.py data\raw\cube_XYZI.xyz ^
    --voxel-size 0.1 ^
    --normal-estimation True ^
    --orient-outward ^
    --spectral-min-k 2 ^
    --spectral-max-k 8 ^
    --spectral-knn 35 ^
    --spectral-clustering-type normal-multifeature ^
    --fuzzy-m 1.8 ^
    --fuzzy-iterations 120 ^
    --dbscan-eps 8 ^
    --dbscan-min-samples 30 ^
    --min-cluster-points 100 ^
    --ransac-threshold 0.35 ^
    --ransac-iterations 600 ^
    --output-dir outputs/cube_XYZI_normals_normalmaulti

# 无向图（法向为点、法向为边）
python main.py data_test_clusteringanalysis\cube.xyz ^
    --spectral-min-k 3 ^
    --spectral-max-k 8 ^
    --voxel-size 0.5 ^
    --spectral-knn 20 ^
    --spectral-clustering-type normal-only ^
    --fuzzy-m 2.0 ^
    --fuzzy-iterations 100 ^
    --dbscan-eps 4 ^
    --dbscan-min-samples 30 ^
    --min-cluster-points 100 ^
    --ransac-threshold 0.35 ^
    --ransac-iterations 600 ^
    --output-dir outputs/cube_no_ne_normalonly ^
    --normal-estimation False

# 无向图（法向为点、多特征为边）
python main.py data_test_clusteringanalysis\cube.xyz ^
    --spectral-min-k 3 ^
    --spectral-max-k 8 ^
    --voxel-size 0.05 ^
    --spectral-knn 55 ^
    --spectral-clustering-type normal-multifeature ^
    --fuzzy-m 2.0 ^
    --fuzzy-iterations 100 ^
    --dbscan-eps 4 ^
    --dbscan-min-samples 30 ^
    --min-cluster-points 100 ^
    --ransac-threshold 0.35 ^
    --ransac-iterations 600 ^
    --output-dir outputs/cube_no_ne_normalmulti ^
    --normal-estimation False

python main.py data\raw\prism_triangular_XYZ.txt ^
    --voxel-size 0.5 ^
    --normal-estimation True ^
    --orient-outward ^
    --spectral-min-k 2 ^
    --spectral-max-k 8 ^
    --spectral-knn 35 ^
    --spectral-clustering-type normal-multifeature ^
    --fuzzy-m 1.5 ^
    --fuzzy-iterations 100 ^
    --dbscan-eps 3 ^
    --dbscan-min-samples 30 ^
    --min-cluster-points 100 ^
    --ransac-threshold 0.35 ^
    --ransac-iterations 600 ^
    --output-dir outputs/prism_triangular_XYZ_normalmaulti

python main.py data\raw\dodecahedron_XYZ.txt ^
    --voxel-size 0.1 ^
    --normal-estimation True ^
    --orient-outward ^
    --spectral-min-k 2 ^
    --spectral-max-k 8 ^
    --spectral-knn 35 ^
    --spectral-clustering-type normal-multifeature ^
    --fuzzy-m 1.8 ^
    --fuzzy-iterations 120 ^
    --dbscan-eps 8 ^
    --dbscan-min-samples 30 ^
    --min-cluster-points 100 ^
    --ransac-threshold 0.35 ^
    --ransac-iterations 600 ^
    --output-dir outputs/dodecahedron_XYZ_normalmaulti

```

### terrace_XYZ_xyz_normals.txt

约 30.7 万点，坐标跨度约 `31.33 x 31.10 x 8.39`，参考历史结果常见约 4 个产状组，推荐候选范围 3-6：

```
# 无向图（法向为点、法向为边）
python main.py data_test_clusteringanalysis\terrace_XYZ_xyz_normals.txt ^
    --spectral-min-k 3 ^
    --spectral-max-k 8 ^
    --voxel-size 0.01 ^
    --spectral-knn 28 ^
    --spectral-clustering-type normal-only ^
    --fuzzy-m 1.8 ^
    --fuzzy-iterations 200 ^
    --dbscan-eps 0.1 ^
    --dbscan-min-samples 30 ^
    --min-cluster-points 100 ^
    --ransac-threshold 3.2 ^
    --ransac-iterations 600 ^
    --output-dir outputs/terrace_XYZ_xyz_normals_no_ne_normalonly ^
    --normal-estimation False

# 无向图（法向为点、多特征为边）
python main.py data_test_clusteringanalysis\terrace_XYZ_xyz_normals.txt ^
    --voxel-size 0.01 ^
    --normal-estimation False ^
    --spectral-min-k 2 ^
    --spectral-max-k 8 ^
    --spectral-knn 35 ^
    --spectral-clustering-type normal-multifeature ^
    --fuzzy-m 1.8 ^
    --fuzzy-iterations 200 ^
    --dbscan-eps 0.1 ^
    --dbscan-min-samples 30 ^
    --min-cluster-points 100 ^
    --ransac-threshold 3.2 ^
    --ransac-iterations 600 ^
    --output-dir outputs/terrace_XYZ_xyz_normals_no_ne_normalmaulti

# normal-estimation True

python main.py data\raw\Terrace.xyz ^
    --voxel-size 1.5 ^
    --normal-estimation True ^
    --orient-away-from-point 0 0 0 ^
    --spectral-min-k 2 ^
    --spectral-max-k 8 ^
    --spectral-knn 35 ^
    --spectral-clustering-type normal-multifeature ^
    --fuzzy-m 1.8 ^
    --fuzzy-iterations 120 ^
    --dbscan-eps 5 ^
    --dbscan-min-samples 30 ^
    --min-cluster-points 100 ^
    --ransac-threshold 3.2 ^
    --ransac-iterations 600 ^
    --output-dir outputs/Terrace_normalmaulti


### Ouray.xyz

约 60.0 万点，坐标跨度约 `1382.52 x 1765.17 x 1441.24`，大尺度野外场景，推荐候选范围 4-7：

```powershell
python main.py data/raw/Ouray.xyz --spectral-min-k 4 --spectral-max-k 7 --voxel-size 18.0 --normal-patch-size 160 --spectral-knn 28 --fuzzy-m 2.0 --fuzzy-iterations 120 --dbscan-eps 35.0 --dbscan-min-samples 28 --min-cluster-points 260 --ransac-threshold 5.0 --ransac-iterations 900 --output-dir outputs/Ouray --no-visualize

# 无向图（法向为点、法向为边）
python main.py data\raw\Ouray.xyz ^
    --voxel-size 13.5 ^
    --normal-estimation True ^
    --orient-toward-point 0 0 0 ^
    --spectral-min-k 2 ^
    --spectral-max-k 8 ^
    --spectral-knn 85 ^
    --spectral-clustering-type normal-only ^
    --fuzzy-m 1.5 ^
    --fuzzy-iterations 100 ^
    --dbscan-eps 0.02 ^
    --dbscan-min-samples 50 ^
    --min-cluster-points 100 ^
    --ransac-threshold 3.2 ^
    --ransac-iterations 600 ^
    --output-dir outputs/Ouray_normalonly
  

# 无向图（法向为点、多特征为边）
python main.py data_test_clusteringanalysis\Ouray.xyz ^
    --spectral-min-k 3 ^
    --spectral-max-k 8 ^
    --voxel-size 4 ^
    --spectral-knn 80 ^
    --spectral-clustering-type normal-multifeature ^
    --fuzzy-m 1.5 ^
    --fuzzy-iterations 200 ^
    --dbscan-eps 30 ^
    --dbscan-min-samples 6 ^
    --min-cluster-points 100 ^
    --ransac-threshold 3.2 ^
    --ransac-iterations 600 ^
    --output-dir outputs/Ouray_no_ne_normalmulti ^
    --normal-estimation False

    --spectral-clustering-type normal-only

    --spectral-clustering-type normal-multifeature

# normal estimation True

python main.py data\raw\Ouray_section.xyz ^
    --voxel-size 0.1 ^
    --normal-estimation True ^
    --orient-toward-point 0 0 0 ^
    --spectral-min-k 2 ^
    --spectral-max-k 8 ^
    --spectral-knn 35 ^
    --spectral-clustering-type normal-multifeature ^
    --fuzzy-m 1.8 ^
    --fuzzy-iterations 120 ^
    --dbscan-eps 0.2 ^
    --dbscan-min-samples 50 ^
    --min-cluster-points 100 ^
    --ransac-threshold 3.2 ^
    --ransac-iterations 600 ^
    --output-dir outputs/Ouray_section_normalmaulti

    --orient-toward-point 0 0 0

    --orient-away-from-point 0 0 0
