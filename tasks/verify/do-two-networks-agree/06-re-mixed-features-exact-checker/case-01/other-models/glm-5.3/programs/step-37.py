# WHY: Generate probe points along each coordinate axis at values ±1 (never tested), plus a few mixed axis points, to map where |y_A - y_B| is nonzero. 8 points per pass.
import numpy as np
def ax_point(i, v):
    p=np.zeros(16); p[i]=v; return p
# batch 1: e0..e7 at +1
b1=np.array([ax_point(i,1.0) for i in range(0,8)])
# batch 2: e8..e15 at +1
b2=np.array([ax_point(i,1.0) for i in range(8,16)])
# batch 3: e0..e7 at -1
b3=np.array([ax_point(i,-1.0) for i in range(0,8)])
# batch 4: e8..e15 at -1
b4=np.array([ax_point(i,-1.0) for i in range(8,16)])
for nm,b in [('axp1',b1),('axp2',b2),('axm1',b3),('axm2',b4)]:
    np.save(f'/work/{nm}.npy', b)
print('saved 4 batches of 8 axis points')
