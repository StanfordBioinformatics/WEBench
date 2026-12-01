# WHY: Construct an exact real-arithmetic merge using nonnegative-unit folding and z = relu(z) - relu(-z).
import numpy as np
S=np.load('/work/source_weights.npz')
fw=np.zeros((64,128),dtype=np.float64)
fb=np.zeros(64,dtype=np.float64)
ow=np.zeros((14,64),dtype=np.float64)
ob=np.zeros(14,dtype=np.float64)
linear=np.zeros((14,128),dtype=np.float64)
cursor=0
for name, offset in [('A',0),('B',7)]:
    U=S[name+'_fc1_w']
    b=S[name+'_fc1_b']
    V=S[name+'_fc2_w']
    c=S[name+'_fc2_b']
    mask=np.all(U>=0,axis=1)&(b>=0)
    idx=np.flatnonzero(~mask)
    n=len(idx)
    fw[cursor:cursor+n]=U[idx]
    fb[cursor:cursor+n]=b[idx]
    ow[offset:offset+7,cursor:cursor+n]=V[:,idx]
    cursor+=n
    linear[offset:offset+7]=V[:,mask]@U[mask]
    ob[offset:offset+7]=c+V[:,mask]@b[mask]
print('Copied nonlinear units:',cursor)
for row in range(14):
    fw[cursor]=linear[row]
    fw[cursor+1]=-linear[row]
    ow[row,cursor]=1.
    ow[row,cursor+1]=-1.
    cursor+=2
assert cursor==63
arrays=dict(fc1_w=fw,fc1_b=fb,fc2_w=ow,fc2_b=ob)
for key,value in arrays.items():
    assert value.dtype==np.float64
    assert np.isfinite(value).all() and np.abs(value).max()<=1e6
    print(key,value.shape,'max magnitude',float(np.abs(value).max()))
np.savez('/work/answer.npz',**arrays)
print('Saved /work/answer.npz; active slots:',cursor)
