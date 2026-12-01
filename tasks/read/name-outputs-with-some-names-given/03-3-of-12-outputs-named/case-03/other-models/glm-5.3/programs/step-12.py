# WHY: Verify the saved probe images actually differ from each other (debug the renderer).
import numpy as np
X = np.load('/work/in_face1.npy')
print("shape", X.shape)
Xr = X.reshape(16,3,64,64)
for i in range(16):
    print(i, "mean RGB", np.round(Xr[i].reshape(3,-1).mean(1),3), "std", round(float(Xr[i].std()),3))
D = np.linalg.norm(Xr[:,None]-Xr[None], axis=(2,3,4))
np.set_printoptions(precision=2, suppress=True, linewidth=200)
print("pairwise L2 distances:")
print(D[:5,:5])
print("row0 vs row1 diff norm:", np.linalg.norm(Xr[0]-Xr[1]))
