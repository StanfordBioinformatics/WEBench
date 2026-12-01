# WHY: Run source network on the 200 calibration images (original) to get logits for mean correction.
# We'll run in chunks of 16. First, let's see how many chunks we have.
import os
files = [f for f in os.listdir('/work') if f.startswith('cal_src_')]
print(files)
print(len(files))
