# WHY: Construct the stated weight-only shared-linear-mode GRU, retaining both nonlinear cores exactly; generate independent test inputs without running networks.
import numpy as np
D=np.load('/work/sources.npz')
L=np.load('/work/linear_blocks.npz')
S=np.load('/work/subspace_analysis.npz')
H=72; d=15; scale=1e-3
Q=S['joint_Q'][:,:d]
M=S['joint_M']; J=S['joint_J']
wi=np.zeros((3,H,8),dtype=np.float64)
wh=np.zeros((3,H,H),dtype=np.float64)
bi=np.zeros((3,H),dtype=np.float64)
bh=np.zeros((3,H),dtype=np.float64)
V=np.zeros((8,H),dtype=np.float64)
c=np.concatenate([D['A_c'],D['B_c']]).astype(np.float64)
# Saturated constant gates implement an almost-linear recurrence at a small state scale.
bi[0,:d]=80
bi[1,:d]=-80
wi[2,:d]=scale*(Q.T@J[:,:8])
wh[2,:d,:d]=Q.T@M@Q
bi[2,:d]=scale*(Q.T@J[:,8])
for j,p in enumerate(['A','B']):
    srcL,srcN=L[p+'_L'],L[p+'_N']
    dst=np.arange(d+15*j,d+15*(j+1))
    Qp=Q[j*49:(j+1)*49]
    swi=D[p+'_W_ih'].reshape(3,64,8)
    swh=D[p+'_W_hh'].reshape(3,64,64)
    wi[:,dst]=swi[:,srcN]
    bi[:,dst]=D[p+'_b_ih'].reshape(3,64)[:,srcN]
    bh[:,dst]=D[p+'_b_hh'].reshape(3,64)[:,srcN]
    for g in range(3):
        wh[g][np.ix_(dst,np.arange(d))]=swh[g][np.ix_(srcN,srcL)]@Qp/scale
        wh[g][np.ix_(dst,dst)]=swh[g][np.ix_(srcN,srcN)]
    V[4*j:4*j+4,:d]=D[p+'_V'][:,srcL]@Qp/scale
    V[4*j:4*j+4,dst]=D[p+'_V'][:,srcN]
ans=dict(W_ih=wi.reshape(216,8),W_hh=wh.reshape(216,72),
         b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
np.savez('/work/answer.npz',**ans)
np.savez('/work/shared_linear.npz',**ans)
print('active units 45; zero-padded units 27')
print('maximum weight magnitude',max(np.max(np.abs(a)) for a in ans.values()))
print('shared invariant-subspace residual',np.linalg.norm(M@Q-Q@(Q.T@M@Q)))
rng=np.random.default_rng(917204)
X=np.zeros((128,256,8),dtype=np.float64)
for x in X:
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49)); value=rng.integers(-64,65)/64
            x[t:min(t+length,256),ch]=value
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        x[:,ch]=rng.integers(-a,a+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))*(1 if rng.random()<.5 else -1)/64
            mode=rng.random()
            b=a if mode<.5 else (-a if mode<.75 else 0.)
            x[t:min(t+length,256),6]=a
            x[t:min(t+length,256),7]=b
            t+=length
        else:
            t+=1
np.save('/work/test_inputs.npy',X)
for i in range(32):
    np.save(f'/work/test_{i:02d}.npy',X[4*i:4*i+4])
print('saved 128 input-law sequences, in batches of four')
