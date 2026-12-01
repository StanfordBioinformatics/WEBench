# WHY: Build a merged GRU from weight-derived reachable subspaces, and generate inputs solely for EXECUTE validation.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
D=np.load('/work/sources.npz'); L=np.load('/work/linear_parts.npz')
H=80
out=dict(W_ih=np.zeros((3*H,8)),W_hh=np.zeros((3*H,H)),
         b_ih=np.zeros(3*H),b_hh=np.zeros(3*H),V=np.zeros((8,H)),
         c=np.concatenate([D['A_c'],D['B_c']]))
meta={}
scale=1e-3
nstart=32
for pi,p in enumerate(['A','B']):
    li=L[p+'_L']; ni=L[p+'_N']; m=len(ni)
    e,u=np.linalg.eigh(L[p+'_P']); U=u[:,-16:]
    Mr=U.T@L[p+'_M']@U
    Br=scale*U.T@L[p+'_U']; dr=scale*U.T@L[p+'_d']
    ids=np.arange(16*pi,16*pi+16); ns=np.arange(nstart,nstart+m)
    out['b_ih'][H+ids]=-50.0
    out['W_ih'][2*H+ids]=Br
    out['b_ih'][2*H+ids]=dr
    out['W_hh'][np.ix_(2*H+ids,ids)]=2*Mr
    T=U/scale
    for g in range(3):
        oldrows=g*64+ni; rows=g*H+ns
        out['W_ih'][rows]=D[p+'_W_ih'][oldrows]
        out['b_ih'][rows]=D[p+'_b_ih'][oldrows]
        out['b_hh'][rows]=D[p+'_b_hh'][oldrows]
        out['W_hh'][np.ix_(rows,ids)]=D[p+'_W_hh'][np.ix_(oldrows,li)]@T
        out['W_hh'][np.ix_(rows,ns)]=D[p+'_W_hh'][np.ix_(oldrows,ni)]
    outs=np.arange(pi*4,pi*4+4)
    out['V'][np.ix_(outs,ids)]=D[p+'_V'][:,li]@T
    out['V'][np.ix_(outs,ns)]=D[p+'_V'][:,ni]
    print(p, 'controllability eigs',e[-18:], 'subspace dynamics residual',
          np.linalg.norm(L[p+'_M']@U-U@Mr),
          'input residual',np.linalg.norm(L[p+'_U']-U@U.T@L[p+'_U']))
    meta[p+'_U']=U
    meta[p+'_linear_ids']=ids
    meta[p+'_nonlinear_ids']=ns
    nstart+=m
np.savez('/work/linear_merge.npz',**out)
np.savez('/work/answer.npz',**out)
np.savez('/work/linear_merge_meta.npz',**meta)
print('Candidate active units:',nstart,'max parameter',max(np.max(np.abs(x)) for x in out.values()))
# Inspect joint reachability without evaluating a network.
M=block_diag(L['A_M'],L['B_M'])
J=np.vstack([np.column_stack([L[p+'_U'],L[p+'_d']]) for p in ['A','B']])
P=solve_discrete_lyapunov(M,J@J.T)
print('Combined controllability eigenvalues',np.linalg.eigvalsh(P)[-36:])
np.savez('/work/combined_linear.npz',M=M,J=J,P=P)
# Public-law independent input sequences, not passed through any network here.
rng=np.random.default_rng(2026081701)
X=np.zeros((128,256,8),dtype=np.float64)
for i in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            size=int(rng.integers(8,49)); value=int(rng.integers(-64,65))/64
            X[i,t:min(t+size,256),ch]=value; t+=size
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-a,a+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            duration=int(rng.integers(1,4))
            a=int(rng.integers(32,65))*rng.choice([-1,1])/64
            b=a*rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(t+duration,256),6]=a
            X[i,t:min(t+duration,256),7]=b
            t+=duration
        else: t+=1
np.save('/work/validation_inputs.npy',X)
np.save('/work/inputs_first5.npy',X[:5])
print('Validation inputs saved:',X.shape)
