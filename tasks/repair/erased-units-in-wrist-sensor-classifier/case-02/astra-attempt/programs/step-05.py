# WHY: Recover initialization from exact weight remnants and assess weight-kernel structure.
import numpy as np, time
from scipy.spatial.distance import cdist
z=np.load('/work/source_weights.npz')
A,B,C=z['W1'],z['W2'],z['W3']; a=z['b1']
q=np.rint((C[214]+.25)*2**25).astype(np.uint32)
t=time.time(); found=[]
special=[12345,123456,1234567,12345678,314159,271828,161803,8675309,
         20240101,20250101,20260101,20260401,20260201,20260301,20260601,
         1000000,1000001,100003,100019,100043,424242,42424242,123456789]
for seed in special:
    s=np.random.RandomState(seed).randint(0,2**32,size=150000,dtype=np.uint32)&0xffffff
    for off in np.flatnonzero(s==q[0]):
        if off+16<=len(s) and np.array_equal(s[off:off+16],q):
            found.append((seed,int(off),214))
    if found:break
if not found:
    off=36176+214*16
    for seed in range(10000,200000):
        s=np.random.RandomState(seed).randint(0,2**32,size=off+16,dtype=np.uint32)&0xffffff
        if np.array_equal(s[off:off+16],q):
            found.append((seed,off,214));break
print('seed search',found,'seconds',round(time.time()-t,2))
if found:np.save('/work/init_seed.npy',np.array(found))
keep=np.setdiff1d(np.arange(16),z['lost_units'].astype(int))
target=B[keep].T@B[keep]; ix=np.triu_indices(320,1)
def corr(M):return float(np.corrcoef(M[ix],target[ix])[0,1])
for bs in [0,1,3,10]:
    F=np.column_stack([A,bs*a])
    norm=np.linalg.norm(F,axis=1)
    G=F@F.T
    cosine=G/np.outer(norm,norm)
    print('bias scale',bs,'linear',round(corr(G),4),'cosine',round(corr(cosine),4))
    for power in [2,3,4]:
        print('polynomial',power,round(corr((1+cosine)**power),4))
    for bw in [.25,.5,1,2,4]:
        K=np.exp(-(1-cosine)/bw)
        print('angular RBF',bw,round(corr(K),4))
