# WHY: Examine centering information in conv1 weights and biases, plus redundancies between their colour-sum and spatial directions.
import numpy as np
from scipy.optimize import least_squares
w=W['conv1_w']; b=W['conv1_b']
d=w.sum(axis=(2,3))
mu=np.linalg.lstsq(d,-b,rcond=None)[0]
print('implied centre for folded biases assuming small BN offsets',mu,'in [0,1]',mu*.25+.5,'residual',np.round(d@mu+b,2))
print('colour-sums luminance and orthogonal norms, and weights centred in space')
print(np.c_[d.sum(axis=1),np.linalg.norm(d-d.mean(axis=1,keepdims=True),axis=1),np.linalg.norm((w-w.mean(axis=(2,3),keepdims=True)).reshape(32,-1),axis=-1)].round(2))
v=w.reshape(32,-1); v=v/np.linalg.norm(v,axis=1)[:,None]
cc=abs(v@v.T-np.eye(32))
print('max normed cross-weight corr',np.round(cc.max(axis=1),2))
