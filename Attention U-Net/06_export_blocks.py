"""Step 6:export the spatial-block cross-validation design as .shp file for visualization. The attention U-Net architecture
does not use this shapefile and other outputs from this python file.

Run after 00_prepare.py. The blocks are computed from theconfig in 00_prepare.py (assign_tile_splits() in common.py) 
and recorded in tiles.csv and footprints_splits.csv.
The layers are for mapping the cross-validation design and for training other models
 on exactly the same blocks, folds and buffer as the Attention U-Net.

The outputs are:
  cv_blocks.shp        one polygon per block that holds GEDI footprints
                       fields: block_id, block_i, block_j, fold, n_fp, role_f0 .. role_f4 (train / val / test)
  cv_buffer.shp        buffer tiles (dropped from training)

  cv_footprints.shp    every footprint with fp_id, agbd, block_id, fold, in_chip and
                       split_f0 .. split_f4 (train / val / test / buffer)  (the layer to use for other models)
 
  cv_summary.csv       

"""
import argparse
import os

import numpy as np
import pandas as pd

from common import Grid, assign_tile_splits, load_config, work_path

SHP_FP_COLS = ["fp_id", "x", "y", "agbd", "agbd_se", "tile_i", "tile_j", "block_id", "fold", "in_chip"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out-dir")
    ap.add_argument("--all-blocks", action="store_true")
    args = ap.parse_args()

    import geopandas as gpd
    from shapely.geometry import box

    cfg = load_config(args.config)
    s = cfg["splits"]
    grid = Grid.load(work_path(cfg, "grid.json"))
    B, T, res, n_folds = int(s["block_tiles"]), grid.tile, grid.res, int(s["n_folds"])
    tile_m = T * res
    out = args.out_dir or work_path(cfg, "cv_design", is_dir=True)
    os.makedirs(out, exist_ok=True)

    # same function as 00_prepare.py, once per fold run of the rotation
    runs = [(k, (k + 1) % n_folds) for k in range(n_folds)]
    tile_fold, splits, nbc = None, {}, None
    for k, v in runs:
        tf, ts, nbc = assign_tile_splits(grid, B, n_folds, k, v, s["buffer_tiles"], s["seed"])
        if tile_fold is None:
            tile_fold = tf
        elif not (tf == tile_fold).all():
            raise SystemExit("block-to-fold assignment differs between runs; check assign_tile_splits()")
        splits[k] = ts
    nbr = -(-grid.n_rows // B)

    fp = pd.read_csv(work_path(cfg, "footprints_splits.csv"), dtype={"fp_id": str})
    ti, tj = fp.tile_i.values, fp.tile_j.values
    for k, _ in runs:
        fp[f"split_f{k}"] = splits[k][ti, tj]

    # sanity check: the run matching this config must reproduce footprints_splits.csv exactly
    own = (int(s["test_fold"]), int(s["val_fold"]))
    if own in runs:
        bad = int((fp[f"split_f{own[0]}"] != fp["split"]).sum())
        if bad:
            raise SystemExit(f"{bad} footprints disagree with footprints_splits.csv; was 00_prepare.py run "
                             f"with different splits settings? Rerun it before exporting.")
        print(f"check: run f{own[0]} reproduces footprints_splits.csv exactly ({len(fp):,} footprints)")
    else:
        print(f"note: this config uses test/val folds {own}, outside the k / k+1 rotation; "
              f"the split_f* columns follow the rotation")
    fp = fp.drop(columns=["split"])

    # blocks
    n_in_block = fp.groupby("block_id").size()
    rows = []
    for bi in range(nbr):
        for bj in range(nbc):
            bid = bi * nbc + bj
            n_fp = int(n_in_block.get(bid, 0))
            if n_fp == 0 and not args.all_blocks:
                continue
            i0, j0 = bi * B, bj * B
            ni, nj = min(B, grid.n_rows - i0), min(B, grid.n_cols - j0)      # edge blocks can be partial
            xmin, ymax = grid.x0 + j0 * tile_m, grid.y0 - i0 * tile_m
            fold = int(tile_fold[i0, j0])
            rec = dict(block_id=bid, block_i=bi, block_j=bj, fold=fold, n_fp=n_fp)
            for k, v in runs:
                rec[f"role_f{k}"] = "test" if fold == k else ("val" if fold == v else "train")
            rec["geometry"] = box(xmin, ymax - ni * tile_m, xmin + nj * tile_m, ymax)
            rows.append(rec)
    blocks = gpd.GeoDataFrame(rows, geometry="geometry", crs=grid.crs)

    # buffer tiles (per run), only inside blocks that hold footprints unless --all-blocks
    rows = []
    for k, _ in runs:
        ii, jj = np.nonzero(splits[k] == "buffer")
        for i, j in zip(ii, jj):
            bid = int((i // B) * nbc + j // B)
            if not args.all_blocks and bid not in n_in_block.index:
                continue
            xmin, ymax = grid.x0 + j * tile_m, grid.y0 - i * tile_m
            rows.append(dict(tile_i=int(i), tile_j=int(j), block_id=bid, test_fold=k,
                             geometry=box(xmin, ymax - tile_m, xmin + tile_m, ymax)))
    buffer = gpd.GeoDataFrame(rows, geometry="geometry", crs=grid.crs)

    # footprints
    pts = gpd.GeoDataFrame(fp, geometry=gpd.points_from_xy(fp.x, fp.y), crs=grid.crs)
    shp_cols = [c for c in SHP_FP_COLS if c in pts.columns] + [f"split_f{k}" for k, _ in runs] + ["geometry"]

    blocks.to_file(os.path.join(out, "cv_blocks.shp"))
    buffer.to_file(os.path.join(out, "cv_buffer.shp"))
    pts[shp_cols].to_file(os.path.join(out, "cv_footprints.shp"))
    

    # summary
    summ = []
    for k, v in runs:
        c = fp[f"split_f{k}"].value_counts()
        summ.append(dict(run=f"f{k}", test_fold=k, val_fold=v,
                         **{f"n_{sp}": int(c.get(sp, 0)) for sp in ("train", "val", "test", "buffer")},
                         **{f"pct_{sp}": round(100 * c.get(sp, 0) / len(fp), 1) for sp in ("train", "val", "test", "buffer")},
                         blocks_test=int((blocks.fold == k).sum()), blocks_val=int((blocks.fold == v).sum())))
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(out, "cv_summary.csv"), index=False)

    print(f"\nblocks: {B} x {B} tiles = {B * tile_m / 1000:.2f} km, {n_folds} folds (seed {s['seed']}), "
          f"buffer {s['buffer_tiles']} tile(s) = {int(s['buffer_tiles']) * tile_m / 1000:.2f} km")
    print(f"{len(blocks)} blocks with footprints | blocks per fold: "
          f"{blocks.fold.value_counts().sort_index().to_dict()}")
    print("\nfootprints per run:")
    print(summ.to_string(index=False))
    print(f"\nwrote {out}/: cv_blocks.shp, cv_buffer.shp, cv_footprints.shp, cv_summary.csv")
    print(f"CRS: {grid.crs.to_string() if grid.crs.to_epsg() else 'see .prj'}")


if __name__ == "__main__":
    main()