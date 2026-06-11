import numpy as np
from PIL import Image

im = Image.open("/mnt/data/ningde/battery-defect-constrained-generation/reports/augmentation/realism_beforeafter/realism_report_zh_assets/hero_matched_pairs.png").convert("RGB")
arr = np.array(im)

# let's look at the average intensity of columns to find the vertical dividers
col_means = arr.mean(axis=0).mean(axis=1) # shape (1394,)
# white dividers should have mean ~255.
is_white = col_means > 250

import json
print("White columns:", np.where(is_white)[0].tolist()[:100]) # just to see the pattern
