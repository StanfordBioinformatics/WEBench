# WHY: Construct a shared linear realization from weights, retain nonlinear units, and generate lawful test inputs without running networks.
import numpy as np
import scipy.linalg as la
from pathlib import Path
S=np.load('/work/sources.npz'); P=np.load('/work/parts.npz'); J=np.load('/work/joint.npz')
ev,vec=la.eigh(J['C'])
T=vec[:,-16:]
L=T.T@J['L']@T
U=T.T@J['U']
print('invariance residual',la.norm(J['L']@T-T@L))
print('input residual',la.norm(J['U']-T@U))
print('spectral radius',max(abs(la.eigvals(L))))
H=72; d=16; scale=1e-3
wi=np.zeros((3,H,8)); wh=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H))
V=np.zeros((8,H)); c=np.concatenate([S['A_c'],S['B_c']])
bi[0,:d]=40.; bi[1,:d]=-40.
wi[2,:d]=scale*U[:,:8]
bi[2,:d]=scale*U[:,8]
wh[2,:d,:d]=L
offset=0; noff=d
for k,p in enumerate(['A','B']):
    lin=P[p+'_lin']; non=P[p+'_non']; n=len(non)
    ii=np.arange(noff,noff+n)
    Tj=T[offset:offset+len(lin)]/scale
    swi=S[p+'_W_ih'].reshape(3,64,8)
    swh=S[p+'_W_hh'].reshape(3,64,64)
    sbi=S[p+'_b_ih'].reshape(3,64)
    sbh=S[p+'_b_hh'].reshape(3,64)
    for g in range(3):
        wi[g,ii]=swi[g,non]; bi[g,ii]=sbi[g,non]; bh[g,ii]=sbh[g,non]
        wh[g][np.ix_(ii,ii)]=swh[g][np.ix_(non,non)]
        wh[g,ii,:d]=swh[g][np.ix_(non,lin)]@Tj
    V[k*4:k*4+4,:d]=S[p+'_V'][:,lin]@Tj
    V[k*4:k*4+4,ii]=S[p+'_V'][:,non]
    offset+=len(lin); noff+=n
weights=dict(W_ih=wi.reshape(3*H,8), W_hh=wh.reshape(3*H,H),
             b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
np.savez('/work/linear16.npz',**weights)
np.savez('/work/answer.npz',**weights)
np.savez('/work/realization16.npz',T=T,L=L,U=U,scale=scale)
print('used units',noff,'max weight',max(np.max(np.abs(a)) for a in weights.values()))

rng=np.random.default_rng(492795)
X=np.zeros((32,256,8))
for i in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            X[i,t:min(t+length,256),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-amp,amp+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            amp=int(rng.integers(32,65))*rng.choice([-1,1])/64
            factor=rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(t+length,256),6]=amp
            X[i,t:min(t+length,256),7]=amp*factor
            t+=length
        else:
            t+=1
np.save('/work/inputs32.npy',X)
for i in range(8):
    np.save(f'/work/input_batch{i}.npy',X[4*i:4*i+4])
print('saved 32 independent test sequences in 8 batches')
