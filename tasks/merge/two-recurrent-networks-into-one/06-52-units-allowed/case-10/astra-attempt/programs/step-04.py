# WHY: Construct a shared linear-subsystem approximation by weight-derived projection;
# retain every nonlinear core unit exactly. Generate independent evaluation inputs only.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, eigh
S=np.load('/work/sources.npz')
T=np.load('/work/structure.npz')
J=np.load('/work/joint_linear.npz')
A,B=J['A'],J['B']
P=solve_discrete_lyapunov(A,B@B.T)
e,Q=eigh((P+P.T)/2)
Q=Q[:,-15:][:,::-1]
Ar=Q.T@A@Q
Br=Q.T@B
scale=0.01
H=52
wi=np.zeros((3,H,8))
wh=np.zeros((3,H,H))
bi=np.zeros((3,H))
bh=np.zeros((3,H))
V=np.zeros((8,H))
c=np.concatenate([S['A_c'],S['B_c']])
# Shared subsystem occupies units 30:45. r=1/2 and z=0 in float64.
li=np.arange(30,45)
bi[1,li]=-40.0
wi[2,li]=scale*Br[:,:8]
bi[2,li]=scale*Br[:,8]
wh[2][np.ix_(li,li)]=2*Ar
for j,p in enumerate(['A','B']):
    non,lin=T[p+'_non'],T[p+'_lin']
    ni=np.arange(15*j,15*(j+1))
    Qi=Q[49*j:49*(j+1)]/scale
    swi=S[p+'_W_ih'].reshape(3,64,8)
    swh=S[p+'_W_hh'].reshape(3,64,64)
    wi[:,ni]=swi[:,non]
    bi[:,ni]=S[p+'_b_ih'].reshape(3,64)[:,non]
    bh[:,ni]=S[p+'_b_hh'].reshape(3,64)[:,non]
    for g in range(3):
        wh[g][np.ix_(ni,ni)]=swh[g][np.ix_(non,non)]
        wh[g][np.ix_(ni,li)]=swh[g][np.ix_(non,lin)]@Qi
    V[4*j:4*j+4,ni]=S[p+'_V'][:,non]
    V[4*j:4*j+4,li]=S[p+'_V'][:,lin]@Qi
np.savez('/work/answer.npz', W_ih=wi.reshape(3*H,8), W_hh=wh.reshape(3*H,H),
         b_ih=bi.ravel(), b_hh=bh.ravel(), V=V, c=c)
np.savez('/work/projection.npz', Q=Q, Ar=Ar, Br=Br, scale=scale)
print('relative invariance residual', np.linalg.norm(A@Q-Q@Ar)/np.linalg.norm(A@Q))
print('relative input projection residual',np.linalg.norm(B-Q@Br)/np.linalg.norm(B))
print('reduced spectral radius',max(abs(np.linalg.eigvals(Ar))))
print('largest submitted entry',max(np.max(np.abs(x)) for x in [wi,wh,bi,bh,V,c]))
# Full-domain bounds for the linear surrogate's candidate preactivation.
powers=np.eye(98)
gain=np.zeros((98,8))
for k in range(2048):
    gain+=np.abs(powers@B[:,:8])
    powers=powers@A
bias=np.linalg.solve(np.eye(98)-A,B[:,8])
hbound=gain.sum(axis=1)+np.abs(bias)
for j,p in enumerate(['A','B']):
    whs=S[p+'_W_hh'].reshape(3,64,64)
    ls=T[p+'_lin']
    nb=np.abs(S[p+'_W_ih'].reshape(3,64,8)[2,ls]).sum(axis=1)
    nb+=np.abs(T[p+'_b'])+np.abs(T[p+'_r'][:,None]*whs[2][np.ix_(ls,ls)])@hbound[j*49:(j+1)*49]
    print(p,'linear surrogate full-hypercube state bound',hbound[j*49:(j+1)*49].max(),
          'candidate preactivation bound',nb.max())
# Inputs follow the public law; they are not used to construct any weights.
rng=np.random.default_rng(910472)
X=np.zeros((128,256,8),dtype=np.float64)
for i in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            X[i,t:min(256,t+length),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-amp,amp+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            amp=int(rng.integers(32,65))*rng.choice([-1,1])/64
            rel=rng.choice([1,-1,0],p=[0.5,0.25,0.25])
            X[i,t:min(256,t+length),6]=amp
            X[i,t:min(256,t+length),7]=amp*rel
            t+=length
        else:
            t+=1
np.save('/work/validation.npy',X)
for k in range(8):
    np.save('/work/validation_%d.npy'%k,X[16*k:16*k+16])
print('Saved candidate and 128 independent validation sequences.')
