# WHY: The difference D is supported along specific axis segments (e5 in [0.2,0.8], e2 similar). Do a fine scan to find the extremum of D along these axes. 8 points per batch.
import numpy as np
def ax(i,v):
    p=np.zeros(16); p[i]=v; return p
bA=np.array([ax(5,v) for v in [0.30,0.34,0.38,0.42,0.46,0.50,0.54,0.58]])
bB=np.array([ax(2,v) for v in [0.30,0.34,0.38,0.42,0.46,0.50,0.54,0.58]])
bC=np.array([ax(5,v) for v in [-0.3,-0.4,-0.5,-0.6,-0.7,-0.8,-0.9,-1.0]])
bD=np.array([ax(2,v) for v in [-0.3,-0.4,-0.5,-0.6,-0.7,-0.8,-0.9,-1.0]])
np.save('/work/fs_a.npy',bA); np.save('/work/fs_b.npy',bB)
np.save('/work/fs_c.npy',bC); np.save('/work/fs_d.npy',bD)
print('saved')
