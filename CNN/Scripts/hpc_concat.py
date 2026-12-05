
#Packages.
import rasterio
from rasterio.windows import Window
import numpy as np
import os

s1_path = "/path/to/output/folder/s1_mosaic_4326.tif"
s2_path = "/path/to/output/folder/s2_mosaic_4326.tif"
out_path = "/path/to/output/folder/s1_s2_mosaic_4326.tif"

print("Sentinel-1 size (GB):", os.path.getsize(s1_path) / 1e9)
print("Sentinel-2 size (GB):", os.path.getsize(s2_path) / 1e9)

# Window dimensions
block_size = 1024

with rasterio.open(s1_path) as rastr1, rasterio.open(s2_path) as rastr2:

    print("Same CRS:", rastr1.crs == rastr2.crs)
    print("Same dimensions:", rastr1.shape == rastr2.shape)
    print("Same resolution:", np.allclose(rastr1.res, rastr2.res))
    print("Same transform:", rastr1.transform == rastr2.transform)
    print("Same bounds:", np.allclose(rastr1.bounds, rastr2.bounds))
    print("Same data type:", rastr1.dtypes == rastr2.dtypes)
    print("Same nodata value:", rastr1.nodata == rastr2.nodata)

    print("\n--- Sentinel-1 ---")
    print("Dimensions:", rastr1.shape)
    print("Bands:", rastr1.count)
    print("Resolution:", rastr1.res)
    print("Bounds:", rastr1.bounds)
    print("Data types:", rastr1.dtypes)
    print("NoData:", rastr1.nodata)

    print("\n--- Sentinel-2 ---")
    print("Dimensions:", rastr2.shape)
    print("Bands:", rastr2.count)
    print("Resolution:", rastr2.res)
    print("Bounds:", rastr2.bounds)
    print("Data types:", rastr2.dtypes)
    print("NoData:", rastr2.nodata)

    profile = rastr1.profile.copy()
    
    profile.update(
        count = rastr1.count + rastr2.count,
        compress = "lzw",
        BIGTIFF = "YES"
    )

    print("Sentinel-1 bands:")
    for i, name in enumerate(rastr1.descriptions, 1):
        print(i, name)

    print("\nSentinel-2 bands:")
    for i, name in enumerate(rastr2.descriptions, 1):
        print(i, name)

    height = rastr1.height
    width = rastr1.width

    with rasterio.open(out_path, "w", **profile) as dst:

        # Preserve band descriptions
        for i, name in enumerate(rastr1.descriptions, 1):
            dst.set_band_description(i, name)

        for i, name in enumerate(rastr2.descriptions, 1):
            dst.set_band_description(rastr1.count + i, name)

        # Iterate through raster windows
        for row in range(0, height, block_size):
            for col in range(0, width, block_size):

                window = Window(
                    col, row,
                    min(block_size, width - col),
                    min(block_size, height - row)
                )

                # Sentinel-1
                for i in range(1, rastr1.count + 1):
                    data = rastr1.read(i, window = window)
                    dst.write(data, i, window = window)

                # Sentinel-2
                for i in range(1, rastr2.count + 1):
                    data = rastr2.read(i, window = window)
                    dst.write(data, rastr1.count + i, window = window)

            print(f"Processed rows {row}–{min(row + block_size, height)} / {height}")

print("Combined raster saved:", out_path)
