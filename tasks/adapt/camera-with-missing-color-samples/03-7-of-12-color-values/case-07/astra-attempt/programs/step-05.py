# WHY: Generate synthetic inputs solely to verify the fixed analytic rewrite
# through EXECUTE. No network outputs or activations are computed here.
import numpy as np
T = np.load("/work/camera_inverse.npz")
A, C, mu, d = T["A"], T["C"], T["mu"], T["d"]
active = T["active"]
U = np.linalg.svd(C@A[active].T, full_matrices=False)[0]
rng = np.random.default_rng(601)
r, c = np.meshgrid(np.arange(32),np.arange(32),indexing="ij")
photos, cameras = [], []
for n in range(4):
    if n < 2:
        coeff = np.stack([
            np.sin((k+1)*r/17 + n*.3)*np.cos((k+2)*c/23 - n*.4)
            for k in range(7)])
    else:
        coeff = rng.uniform(-1,1,(7,32,32))
    delta = np.einsum("ik,khw->ihw",U,coeff)
    delta *= .9/np.max(np.abs(delta))
    xpatch = mu[:,None,None]+delta
    zpatch = np.einsum("ij,jhw->ihw",A,xpatch)+d[:,None,None]
    def unpatch(p):
        return p.reshape(3,2,2,32,32).transpose(0,3,1,4,2).reshape(3,64,64)
    photos.append(unpatch(xpatch))
    cameras.append(unpatch(zpatch))
inputs = np.asarray(photos+cameras,dtype=np.float32)
np.save("/work/algebra_check_inputs.npy",inputs)
print("Saved four synthetic source/camera pairs, source indices 0–3, camera 4–7.")
print("Standardized input range:",inputs.min(),inputs.max())
print("Recoverable-subspace matrix residual:",
      np.max(np.abs((np.eye(12)-T["B"]@A)@U)))
