# WHY: D is nonzero on a thin set (interior points of faces/edges). Try structured points: for each pair of differing axes (2,5,6) vary one coordinate between its bounds while keeping another at a value; also try points with all coordinates at ±1/2 or ±3/4 with random signs.
import numpy as np
rng=np.random.default_rng(5)
pts=[]
def ax(i,v):
    p=np.zeros(16); p[i]=v; return p
pts.append(ax(2,0.5)+ax(6,-0.5))
pts.append(ax(2,0.25)+ax(6,-1.0))
pts.append(ax(2,1.0)+ax(6,-1.0))
pts.append(ax(2,1.0)+ax(5,1.0)+ax(6,-1.0))
for _ in range(2):
    p=rng.choice([-0.75,0.75],16); pts.append(p)
for _ in range(2):
    p=rng.choice([-0.9,0.9],16); pts.append(p)
np.save('/work/mix2.npy', np.array(pts))
print(np.round(np.array(pts),2))
