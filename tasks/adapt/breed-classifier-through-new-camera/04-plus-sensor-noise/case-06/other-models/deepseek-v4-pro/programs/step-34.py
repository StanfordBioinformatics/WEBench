# WHY: Create smaller chunks of eval sets for EXECUTE (8 images per chunk) to stay within 16 samples per pass.
import numpy as np

orig = np.load('/work/eval_orig.npy')  # (100, 12288)
cam = np.load('/work/eval_cam.npy')  # (100, 12288)

chunk_size = 8
for start in range(0, 100, chunk_size):
    end = min(start + chunk_size, 100)
    np.save(f'/work/orig_{start}_{end-1}.npy', orig[start:end])
    np.save(f'/work/cam_{start}_{end-1}.npy', cam[start:end])
    if start == 0:
        print(f"Saved chunks 0..{end-1}")
print("All chunks saved.")
