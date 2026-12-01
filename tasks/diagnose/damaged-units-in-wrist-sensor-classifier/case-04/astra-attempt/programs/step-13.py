# WHY: Recover and independently verify initialization, then localize overwritten rows through their initialization residuals.
import numpy as np
from scipy.fft import dct
from scipy.optimize import linear_sum_assignment
S=np.load('/work/source.npz')
seed=int(np.load('/work/recovered_seed.npy')[0])
rng=np.random.RandomState(seed)
z=rng.randint(0,2**32,size=80564,dtype=np.uint32)
z=(z & np.uint32(0xffffff)).astype(np.float64)/2**24
I={};off=0
for wn,bn,fan in [('W1','b1',96),('W2','b2',12),('W3','b3',256),('W4','b4',256)]:
    for k in [wn,bn]:
        cnt=S[k].size
        I[k]=((z[off:off+cnt]-.5)*2/np.sqrt(fan)).reshape(S[k].shape)
        off+=cnt
cost=((S['W2'][[107,164],:,None]-I['W2'][[107,164],None,:])**2).sum(0)
rows,cols=linear_sum_assignment(cost)
print('bottleneck permutation',cols,'fingerprint max error',np.sqrt(cost[rows,cols]).max())
if not np.array_equal(cols,np.arange(12)):
    I['W1']=I['W1'][cols];I['b1']=I['b1'][cols];I['W2']=I['W2'][:,cols]
np.savez('/work/init.npz',seed=np.array(seed),**I)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print('independent frozen-column verification, max error',np.max(np.abs(S['W3'][:,[107,164]]-I['W3'][:,[107,164]])))
for k in I:
    print(k,'initial-final correlation',np.corrcoef(I[k].ravel(),S[k].ravel())[0,1],'update norm',np.linalg.norm(S[k]-I[k]))
A=S['W1'];A0=I['W1'];Delta=A-A0
print('unit; raw init correlation; difference init correlation; residual difference norm; residual norm; bias update')
for j in range(12):
    x=np.diff(A[j].reshape(2,48),axis=1).ravel()
    y=np.diff(A0[j].reshape(2,48),axis=1).ravel()
    print(j,np.corrcoef(A[j],A0[j])[0,1],np.corrcoef(x,y)[0,1],np.linalg.norm(x-y),np.linalg.norm(Delta[j]),S['b1'][j]-I['b1'][j])
print('initial biases',I['b1'])
print('update DCT first 8 HR and ST')
F=np.concatenate([dct(Delta[:,:48],norm='ortho'),dct(Delta[:,48:],norm='ortho')],1)
print(np.column_stack([F[:,:8],F[:,48:56]]))
