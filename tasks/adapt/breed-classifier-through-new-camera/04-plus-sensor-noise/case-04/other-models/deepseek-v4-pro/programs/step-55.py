# WHY: Compute linear regression from source(y) logits to source(p) logits on the combined set of 38 images.
import numpy as np

# Load data
# simple test
pass1 = np.load('/work/pass_1.npz')['source__outputs']  # 6,12
pass2 = np.load('/work/pass_2.npz')['source__outputs']  # 6,12
# synth
pass3 = np.load('/work/pass_3.npz')['source__outputs']  # 16,12
pass5 = np.load('/work/pass_5.npz')['source__outputs']  # 16,12
# diverse
pass8 = np.load('/work/pass_8.npz')['source__outputs']  # 16,12
pass11 = np.load('/work/pass_11.npz')['source__outputs']  # 16,12

Y = np.concatenate([pass2, pass5, pass11], axis=0)  # camera logits (zero noise for synth and diverse, but pass2 is y_batch which had zero noise? Actually pass2 was on y_batch (simple test with zero noise). pass5 was synth_y_zero, pass11 was diverse_y_zero.)
P = np.concatenate([pass1, pass3, pass8], axis=0)  # clean logits
print("Y shape:", Y.shape, "P shape:", P.shape)

# Solve least squares: P ≈ Y @ M^T + d
# We'll do: [Y, 1] @ W = P, where W is (13, 12). First 12 rows are M^T, last row is d.
Y_aug = np.hstack([Y, np.ones((Y.shape[0], 1))])  # (38, 13)
W, residuals, rank, s = np.linalg.lstsq(Y_aug, P, rcond=None)
print("W shape:", W.shape)
M = W[:-1, :].T  # 12x12
d = W[-1, :]     # 12
print("M:\n", M)
print("d:", d)

# Compute predictions
P_pred = Y_aug @ W
# Compute R^2 per class
ss_res = np.sum((P - P_pred)**2, axis=0)
ss_tot = np.sum((P - np.mean(P, axis=0))**2, axis=0)
r2 = 1 - ss_res / ss_tot
print("R^2 per class:", r2)

# Check agreement improvement on the training set
cls_p = np.argmax(P, axis=1)
cls_pred = np.argmax(P_pred, axis=1)
print("Training agreement (linear map):", np.mean(cls_p == cls_pred))

# Also check agreement if we just use Y (source on camera) directly
cls_y = np.argmax(Y, axis=1)
print("Source on camera agreement:", np.mean(cls_p == cls_y))
