# WHY: Differences found along axes 2 (+1: -0.0556), 5 (+1: -0.0148), 6 (-1: +0.1258). Scan these axes at intermediate values and in combination, to find where |D| is large. 8 points per batch.
import numpy as np
def ax(i,v):
    p=np.zeros(16); p[i]=v; return p
# batch A: e2 and e5 scans
bA=np.array([ax(2,0.2),ax(2,0.4),ax(2,0.6),ax(2,0.8),
             ax(5,0.2),ax(5,0.4),ax(5,0.6),ax(5,0.8)])
# batch B: e6 negative scan and combinations
bB=np.array([ax(6,-0.2),ax(6,-0.4),ax(6,-0.6),ax(6,-0.8),
             ax(2,1.0)-ax(6,1.0), ax(2,1.0)+ax(5,1.0)-ax(6,1.0),
             ax(2,1.0)-ax(6,0.5), ax(5,1.0)-ax(6,0.5)])
np.save('/work/scanA.npy',bA); np.save('/work/scanB.npy',bB)
print('saved')
