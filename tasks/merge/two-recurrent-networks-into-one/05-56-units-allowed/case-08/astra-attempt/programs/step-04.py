# WHY: Build a merged candidate by weight-only reachable-subspace projection and a small-signal GRU realization.
import numpy as np
from scipy.linalg import block_diag
D=np.load('/work/sources.npz'); S=np.load('/work/linear.npz')
L=block_diag(S['A_L'],S['B_L'])
U=np.vstack([S['A_U'],S['B_U']]); b=np.r_[S['A_b'],S['B_b']]
F=np.column_stack([U,b])
K=F.copy(); parts=[]
for k in range(256):
    parts.append(K)
    K=L@K
R,sv,_=np.linalg.svd(np.column_stack(parts),full_matrices=False)
print('joint reachable singular values',sv)
print('relative singular values',sv/sv[0])
# Retain every available linear coordinate; no behavior-dependent choice.
P=R[:,:26]
Lr=P.T@L@P; Ur=P.T@U; br=P.T@b
print('projection residuals',np.linalg.norm(L@P-P@Lr),np.linalg.norm(U-P@Ur),np.linalg.norm(b-P@br))
print('reduced spectral radius',max(abs(np.linalg.eigvals(Lr))))
H=56; eps=1e-3
wi=np.zeros((3,H,8)); wh=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H))
v=np.zeros((8,H)); c=np.r_[D['A_c'],D['B_c']]
bi[0,:26]=40.; bi[1,:26]=-40.
wi[2,:26]=eps*Ur; wh[2,:26,:26]=Lr; bi[2,:26]=eps*br
offset=26; soff=0
for j,p in enumerate(['A','B']):
    s=S[p+'_small']; q=S[p+'_nonlinear']; n=len(q)
    w0=D[p+'_W_ih'].reshape(3,64,8); w1=D[p+'_W_hh'].reshape(3,64,64)
    wi[:,offset:offset+n]=w0[:,q]
    bi[:,offset:offset+n]=D[p+'_b_ih'].reshape(3,64)[:,q]
    bh[:,offset:offset+n]=D[p+'_b_hh'].reshape(3,64)[:,q]
    for g in range(3):
        wh[g,offset:offset+n,:26]=w1[g][np.ix_(q,s)]@P[soff:soff+len(s)]/eps
        wh[g,offset:offset+n,offset:offset+n]=w1[g][np.ix_(q,q)]
    v[4*j:4*j+4,:26]=D[p+'_V'][:,s]@P[soff:soff+len(s)]/eps
    v[4*j:4*j+4,offset:offset+n]=D[p+'_V'][:,q]
    offset+=n; soff+=len(s)
out=dict(W_ih=wi.reshape(168,8),W_hh=wh.reshape(168,56),
         b_ih=bi.ravel(),b_hh=bh.ravel(),V=v,c=c)
np.savez('/work/linear_merge.npz',**out)
np.savez('/work/answer.npz',**out)
np.savez('/work/projection.npz',P=P,L=L,U=U,b=b,sv=sv)
print('maximum submitted magnitude',max(np.max(abs(a)) for a in out.values()))
# Generate test sequences from the stated law, without running any network.
rng=np.random.default_rng(73109); N=4; T=256
x=np.zeros((N,T,8))
for i in range(N):
    for ch in range(3):
        t=0
        while t<T:
            length=int(rng.integers(8,49))
            x[i,t:min(t+length,T),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        x[i,:,ch]=rng.integers(-a,a+1,T)/64
    t=0
    while t<T:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=rng.integers(32,65)*rng.choice([-1,1])/64
            mode=rng.choice([1,-1,0],p=[.5,.25,.25])
            x[i,t:min(t+length,T),6]=a
            x[i,t:min(t+length,T),7]=a*mode
            t+=length
        else:
            t+=1
np.save('/work/probe.npy',x)
