Put the trained GAM-Net checkpoint here.

The bundled default checkpoint is `ckpt_300.pt`. It is copied from:

```text
D:\Code\Research\my_papers\Orientation_research\02Learning-basedNormalEstimation\gam-net-normal-main-main\log\260528_131756_232259_merged\ckpts\ckpt_300.pt
```

The pipeline looks for `src/gamnet/checkpoints/ckpt_300.pt` by default:

```powershell
python main.py data/raw/cube_XYZI.xyz --no-visualize
```

You can also pass a specific file:

```powershell
python main.py data/raw/cube_XYZI.xyz --normal-checkpoint src/gamnet/checkpoints/ckpt_300.pt --no-visualize
```
