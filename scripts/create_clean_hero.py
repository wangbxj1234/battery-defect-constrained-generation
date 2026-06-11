import numpy as np
from PIL import Image

im1 = Image.open("/mnt/data/ningde/battery-defect-constrained-generation/reports/augmentation/realism_beforeafter/realism_report_zh_assets/group_00_image_1390.png").convert("RGB")
im2 = Image.open("/mnt/data/ningde/battery-defect-constrained-generation/reports/augmentation/realism_beforeafter/realism_report_zh_assets/group_01_image_2100.png").convert("RGB")

arr1 = np.array(im1)
arr2 = np.array(im2)

# group_00 and group_01 each have header rows! We probably want to remove the header from im2.
# In build_realism_report_pdf.py:
# header = Image.new("RGB", (INFO_W + 3 * CELL_W, 38), (255, 255, 255)) -> height 38
# Let's crop out the first 38 pixels of arr2.
arr2_no_header = arr2[38:, :, :]

new_arr = np.concatenate([arr1, arr2_no_header], axis=0)

new_im = Image.fromarray(new_arr)
new_im.save("/mnt/data/ningde/battery-defect-constrained-generation/reports/augmentation/realism_beforeafter/realism_report_zh_assets/hero_3cols_clean.png")
print("Saved clean 3-col hero image!")
