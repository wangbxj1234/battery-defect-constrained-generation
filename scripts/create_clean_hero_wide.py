import numpy as np
from PIL import Image

im1 = Image.open("/mnt/data/ningde/battery-defect-constrained-generation/reports/augmentation/realism_beforeafter/realism_report_zh_assets/group_00_image_1899.png").convert("RGB")
im2 = Image.open("/mnt/data/ningde/battery-defect-constrained-generation/reports/augmentation/realism_beforeafter/realism_report_zh_assets/group_01_image_1840.png").convert("RGB")

# Stack them horizontally!
arr1 = np.array(im1)
arr2 = np.array(im2)

new_arr = np.concatenate([arr1, arr2], axis=1)

new_im = Image.fromarray(new_arr)
new_im.save("/mnt/data/ningde/battery-defect-constrained-generation/reports/augmentation/realism_beforeafter/realism_report_zh_assets/hero_3cols_clean_wide.png")
print("Saved wide clean 3-col hero image!")
