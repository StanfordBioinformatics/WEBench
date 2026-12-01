# WHY: Search exact weight remnants at varying offsets; inspect parameter-summary correspondences.
import numpy as np,time
z=np.load('/work/source_weights.npz')
A,B,C=z['W1'],z['W2'],z['W3']; a,b,c=z['b1'],z['b2'],z['b3']
q=np.rint((C[214]+.25)*2**25).astype(np.uint32)
t=time.time(); found=[]
for seed in range(10000):
    N=1000000 if seed<200 else 200000
    s=np.random.RandomState(seed).randint(0,2**32,size=N,dtype=np.uint32)&0xffffff
    for off in np.flatnonzero(s==q[0]):
        if off+16<=N and np.array_equal(s[off:off+16],q):
            found.append((seed,int(off),214));break
    if found:break
print('varying-offset seed search',found,'seconds',round(time.time()-t,2))
if found:np.save('/work/init_seed.npy',np.array(found))
keep=np.setdiff1d(np.arange(16),z['lost_units'].astype(int))
F=np.column_stack([np.ones(320),a,A[:,:48].sum(1),A[:,48:].sum(1),
                   np.linalg.norm(A[:,:48],axis=1),np.linalg.norm(A[:,48:],axis=1),
                   a*a,np.maximum(a,0)])
P=B@F
features=np.column_stack([np.ones(16),C.sum(0),C.T@c,C.T@(c*c),C.T@np.maximum(c,0),
                          C.T@np.linalg.norm(z['W4'],axis=0),
                          np.linalg.norm(C,axis=0)])
names=['W2 sum','W2 b1','W2 HRsum','W2 StepsSum','W2 HRnorm','W2 Stepsnorm','W2 b1sq','W2 positive-b1']
cn=['constant','C sum','C^T b3','C^T b3^2','C^T positive-b3','C^T W4colnorm','C norm']
for i,name in enumerate(names):
    print(name,[(cn[j],round(float(np.corrcoef(P[keep,i],features[keep,j])[0,1]),3)) for j in range(1,7)])
