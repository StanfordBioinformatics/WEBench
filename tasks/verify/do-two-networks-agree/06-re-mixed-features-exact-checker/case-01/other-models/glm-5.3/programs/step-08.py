# WHY: The certificate construction shows that layer-2 and layer-3 units have NO proportional counterparts across networks (512 singleton groups), so the outputs as expressions differ substantially (constant difference alone is 86.75). This strongly suggests case D. Test with EXECUTE on a few points to find a counterexample with |y_A - y_B| > 1.
import numpy as np
rng = np.random.default_rng(0)
pts = []
pts.append(np.zeros(16))
pts.append(np.ones(16))
pts.append(-np.ones(16))
pts.append(np.array([1.0 if i%2==0 else -1.0 for i in range(16)]))
for _ in range(4):
    pts.append(rng.uniform(-1,1,16))
pts = np.array(pts)
np.save('/work/pts.npy', pts)
print(pts)
