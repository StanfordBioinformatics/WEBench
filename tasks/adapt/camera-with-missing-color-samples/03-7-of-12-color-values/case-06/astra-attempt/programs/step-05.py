# WHY: Prepare synthetic source/camera input pairs in the reconstruction's
# exactly recoverable affine subspace, solely for an EXECUTE implementation check.
import numpy as np
R = np.load("/work/reconstruction.npz")
A, L, mu = R["A"], R["L"], R["mu"]
rng = np.random.default_rng(24017)
yy, xx = np.mgrid[:32,:32]
raw = [
    rng.standard_normal((12,32,32)),
    np.stack([np.sin((i%3+1)*xx/11 + i*.4)*
              np.cos((i%4+1)*yy/13 - i*.2) for i in range(12)])
]
originals, cameras = [], []
for u in raw:
    centered = (L @ A @ u.reshape(12,-1)).reshape(12,32,32)
    centered *= 1.2/np.max(np.abs(centered))
    cells = mu[:,None,None]+centered
    camera_cells = (A @ cells.reshape(12,-1)+R["d"][:,None]).reshape(12,32,32)
    def unpack(z):
        return z.reshape(3,2,2,32,32).transpose(0,3,1,4,2).reshape(3,64,64)
    originals.append(unpack(cells))
    cameras.append(unpack(camera_cells))
inputs = np.asarray(originals+cameras,dtype=np.float32)
np.save("/work/equivalence_inputs.npy",inputs)
print("Input order: original 0, original 1, camera 0, camera 1")
print("Shape:",inputs.shape,"range:",inputs.min(),inputs.max())
print("Candidate unchanged.")
