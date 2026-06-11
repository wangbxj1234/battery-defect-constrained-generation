import numpy as np
from PIL import Image

im = Image.open("/mnt/data/ningde/battery-defect-constrained-generation/reports/augmentation/realism_beforeafter/realism_report_zh_assets/hero_matched_pairs.png").convert("RGB")
arr = np.array(im)

# Col 0: 0 to 349 (including the right margin)
# Col 1: 350 to 703 (including the right margin)
# Col 2: 704 to 1053 (skip this!)
# Col 3: 1054 to 1393 (the end)

col0 = arr[:, 0:345]  # original defect + 5px margin
col1 = arr[:, 345:698] # physical paste + some margin
col3 = arr[:, 1048:1394] # final generated + margin

# Stack them horizontally
new_arr = np.concatenate([col0, col1, col3], axis=1)

new_im = Image.fromarray(new_arr)
new_im.save("/mnt/data/ningde/battery-defect-constrained-generation/reports/augmentation/realism_beforeafter/realism_report_zh_assets/hero_matched_pairs_3cols.png")
print("Saved 3-column image!")
