# WHY: Evaluate candidate12 on cam_batch_0_15 and compare with source predictions from pass9.
import numpy as np

# Load source predictions from pass9
pass9 = np.load('/work/pass_9.npz')
src_logits = pass9['source__outputs']  # shape (16, 12)
src_preds = np.argmax(src_logits, axis=1)
print("Source preds on orig_batch_0_15:", src_preds)

# We will run candidate12 on cam_batch_0_15 in execute block.
# First, print shapes.
cam_batch = np.load('/work/cam_batch_0_15.npy')
print("cam_batch_0_15 shape:", cam_batch.shape)
