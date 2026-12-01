# WHY: Prepare input files for EXECUTE to evaluate source and candidates on 100 synthetic images.
# We'll create 7 batches of original images (16 each, except last 4) and corresponding camera batches.
import numpy as np

orig = np.load('/work/eval_orig.npy')  # (100, 12288)
cam = np.load('/work/eval_cam.npy')    # (100, 12288)

batch_size = 16
n_total = 100
for start in range(0, n_total, batch_size):
    end = min(start + batch_size, n_total)
    orig_batch = orig[start:end]
    cam_batch = cam[start:end]
    # Save as .npy files
    np.save(f'/work/orig_batch_{start}_{end-1}.npy', orig_batch)
    np.save(f'/work/cam_batch_{start}_{end-1}.npy', cam_batch)
    # Also combine into one file for running source on orig and candidate on cam? We'll just run separately.
print("Batches created.")
