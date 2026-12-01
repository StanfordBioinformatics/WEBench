# WHY: Prepare input files for batch 16-31 and verify answer_adj.npz exists.
import numpy as np

# Check that answer_adj.npz exists
try:
    adj = np.load('/work/answer_adj.npz')
    print("answer_adj.npz exists")
except:
    print("answer_adj.npz not found")

# Check that batch files for 16-31 exist
try:
    orig = np.load('/work/orig_batch_16_31.npy')
    cam = np.load('/work/cam_batch_16_31.npy')
    print("orig_batch_16_31.npy shape:", orig.shape)
    print("cam_batch_16_31.npy shape:", cam.shape)
except:
    print("Batch files not found; creating them.")
    # Load full eval sets
    orig_all = np.load('/work/eval_orig.npy')
    cam_all = np.load('/work/eval_cam.npy')
    np.save('/work/orig_batch_16_31.npy', orig_all[16:32])
    np.save('/work/cam_batch_16_31.npy', cam_all[16:32])
    print("Created batch files.")
