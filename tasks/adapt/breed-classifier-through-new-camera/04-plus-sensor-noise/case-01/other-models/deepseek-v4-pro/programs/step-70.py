# WHY: Run source network on the validation original images (5 chunks) to get ground truth predictions.
# We'll do one chunk at a time.
import os
files = sorted([f for f in os.listdir('/work') if f.startswith('val_src_')], key=lambda x: int(x.split('_')[-1].split('.')[0]))
print("Running source on", files[0])
