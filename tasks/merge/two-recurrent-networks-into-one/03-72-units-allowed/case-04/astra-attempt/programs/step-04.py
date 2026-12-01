# WHY: Construct a shared reachable-state realization from weights only; generate public-law inputs without running a network.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
D=np.load('/work/sources.npz'); Lp=np.load('/work/linear_parts.npz')
F=block_diag(Lp['A_F'],Lp['B_F'])
G=np.vstack([Lp['A_G'],Lp['B_G']]); q=np.r_[Lp['A_q'],Lp['B_q']]
J=np.column_stack([G,q])
P=solve_discrete_lyapunov(F,J@J.T)
ev,U=np.linalg.eigh((P+P.T)/2); order=np.argsort(ev)[::-1]; ev=ev[order]; U=U[:,order]
print('joint reachability eigenvalues:',ev)
d=int(np.sum(ev>ev[0]*1e-12)); U=U[:,:d]
print('chosen shared dimension',d,'F subspace residual',np.linalg.norm(F@U-U@(U.T@F@U)),
      'input residual',np.linalg.norm(J-U@(U.T@J)))
assert d+31<=72
s=1e-3; H=72
I=np.zeros((3,H,8)); R=np.zeros((3,H,H)); bi=np.zeros((3,H)); bh=np.zeros((3,H)); V=np.zeros((8,H))
I[2,:d]=s*U.T@G; R[2,:d,:d]=U.T@F@U; bi[2,:d]=s*(U.T@q)
bi[0,:d]=100.; bi[1,:d]=-100.
start=d; offset=0
for a,p in enumerate(['A','B']):
    LL=Lp[p+'_L']; NN=Lp[p+'_N']; m=len(NN); rows=np.arange(start,start+m)
    Ip=D[p+'_W_ih'].reshape(3,64,8); Rp=D[p+'_W_hh'].reshape(3,64,64)
    bip=D[p+'_b_ih'].reshape(3,64); bhp=D[p+'_b_hh'].reshape(3,64)
    Up=U[offset:offset+len(LL)]
    I[:,rows]=Ip[:,NN]; bi[:,rows]=bip[:,NN]; bh[:,rows]=bhp[:,NN]
    for g in range(3):
        R[g][np.ix_(rows,rows)]=Rp[g][np.ix_(NN,NN)]
        R[g][np.ix_(rows,np.arange(d))]=Rp[g][np.ix_(NN,LL)]@Up/s
    V[4*a:4*a+4,:d]=D[p+'_V'][:,LL]@Up/s
    V[4*a:4*a+4,rows]=D[p+'_V'][:,NN]
    start+=m; offset+=len(LL)
c=np.r_[D['A_c'],D['B_c']]
weights=dict(W_ih=I.reshape(3*H,8),W_hh=R.reshape(3*H,H),b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
np.savez('/work/shared_linear.npz',**weights)
np.savez('/work/reduction.npz',U=U,F=F,G=G,q=q,evals=ev,scale=s)
print('candidate uses',start,'units; maximum weight',max(np.abs(v).max() for v in weights.values()))
rng=np.random.default_rng(325170)
def inputs(n,T=256):
    x=np.zeros((n,T,8))
    for i in range(n):
        for j in range(3):
            t=0
            while t<T:
                length=int(rng.integers(8,49))
                x[i,t:min(T,t+length),j]=rng.integers(-64,65)/64
                t+=length
        for j in range(3,6):
            a=int(rng.integers(16,65)); x[i,:,j]=rng.integers(-a,a+1,size=T)/64
        t=0
        while t<T:
            if rng.random()<1/24:
                length=int(rng.integers(1,4)); a=rng.integers(32,65)*rng.choice([-1,1])/64
                b=a*rng.choice([1,-1,0],p=[.5,.25,.25])
                x[i,t:min(T,t+length),6]=a; x[i,t:min(T,t+length),7]=b
                t+=length
            else: t+=1
    return x
for k in range(10): np.save(f'/work/inputs_{k}.npy',inputs(5))
