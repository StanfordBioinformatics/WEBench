# WHY: Map the difference region: sample random directions at radii 0.15, 0.3, 0.5 plus axis/diagonal directions, to find where |y_A-y_B| is largest.
import numpy as np
rng = np.random.default_rng(7)
def make_batch(radius, nrand=5, seed=None):
    pts=[]
    # axis directions
    for i in range(0,16,5):
        d=np.zeros(16); d[i]=1.0
        pts.append(radius*d)
    # diagonal
    d=np.ones(16)/4.0
    pts.append(radius*d)
    # random directions (unit 2-norm)
    r = np.random.default_rng(seed if seed is not None else radius*1000)
    for _ in range(16-len(pts)):
        v=r.uniform(-1,1,16); v/=np.linalg.norm(v)
        pts.append(radius*v)
    return np.array(pts)
b1=make_batch(0.15,seed=11)
b2=make_batch(0.3,seed=22)
b3=make_batch(0.5,seed=33)
np.save('/work/b_r015.npy',b1)
np.save('/work/b_r030.npy',b2)
np.save('/work/b_r050.npy',b3)
print('b1 rows'); [print(np.round(p,3)) for p in b1]
print('b2 rows'); [print(np.round(p,3)) for p in b2]
print('b3 rows'); [print(np.round(p,3)) for p in b3]
