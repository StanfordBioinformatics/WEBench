# WHY: Prepare eight deterministic, mildly shifted inputs for EXECUTE-only robustness comparisons.
# This transforms images only; it does not evaluate or fit any network.
import numpy as np
X = np.load("/work/source_arrays.npz")["X_cal"]
indices = [0,9,18,27,36,45,54,63]
directions = [(0,1),(0,-1),(1,0),(-1,0)]*2
images = []
for index,(dy,dx) in zip(indices,directions):
    image = X[index].reshape(8,8)
    shifted = np.zeros_like(image)
    sy = slice(max(0,-dy),min(8,8-dy))
    sx = slice(max(0,-dx),min(8,8-dx))
    ty = slice(max(0,dy),min(8,8+dy))
    tx = slice(max(0,dx),min(8,8+dx))
    shifted[ty,tx] = image[sy,sx]
    blended = np.round(16*(.75*image+.25*shifted))/16
    images.append(blended.ravel())
images = np.asarray(images,dtype=np.float64)
np.save("/work/robust_0.npy",images[:4])
np.save("/work/robust_1.npy",images[4:])
np.save("/work/robust_all.npy",images)
print("Prepared 8 inputs; pixel range:",images.min(),images.max())
print("No weights changed.")
