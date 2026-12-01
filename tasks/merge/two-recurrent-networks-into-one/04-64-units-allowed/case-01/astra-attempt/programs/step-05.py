# WHY: Construct two analytic reductions from weight subspaces, and generate legal evaluation inputs without running networks.
import numpy as np
from scipy.linalg import block_diag, qr
S=np.load("/work/sources.npz")
D=np.load("/work/structure.npz")
J=np.load("/work/joint_linear.npz")
Q=J["Q"][:,:16]; L=J["L"]; G=J["G"]
wi=np.vstack([S[p+"_W_ih"].reshape(3,64,8)[2,D[p+"_lin"]] for p in ("A","B")])
wh=block_diag(*[S[p+"_W_hh"].reshape(3,64,64)[2][np.ix_(D[p+"_lin"],D[p+"_lin"])] for p in ("A","B")])
bi=np.concatenate([S[p+"_b_ih"].reshape(3,64)[2,D[p+"_lin"]] for p in ("A","B")])
bh=np.concatenate([S[p+"_b_hh"].reshape(3,64)[2,D[p+"_lin"]] for p in ("A","B")])
r=np.concatenate([D[p+"_r"] for p in ("A","B")])
z=np.concatenate([D[p+"_z"] for p in ("A","B")])
def base(decoder):
    k=decoder.shape[1]
    N={"W_ih":np.zeros((192,8)), "W_hh":np.zeros((192,64)),
       "b_ih":np.zeros(192), "b_hh":np.zeros(192), "V":np.zeros((8,64)),
       "c":np.concatenate([S[p+"_c"] for p in ("A","B")])}
    for j,p in enumerate(("A","B")):
        non=D[p+"_non"]; lin=D[p+"_lin"]
        dst=np.arange(16*j,16*(j+1))
        srcwi=S[p+"_W_ih"].reshape(3,64,8)
        srcwh=S[p+"_W_hh"].reshape(3,64,64)
        srcbi=S[p+"_b_ih"].reshape(3,64)
        srcbh=S[p+"_b_hh"].reshape(3,64)
        dec=decoder[48*j:48*(j+1)]
        for g in range(3):
            rr=g*64+dst
            N["W_ih"][rr]=srcwi[g,non]
            N["b_ih"][rr]=srcbi[g,non]
            N["b_hh"][rr]=srcbh[g,non]
            N["W_hh"][np.ix_(rr,dst)]=srcwh[g][np.ix_(non,non)]
            N["W_hh"][np.ix_(rr,np.arange(32,32+k))]=srcwh[g][np.ix_(non,lin)]@dec
        N["V"][np.ix_(np.arange(j*4,j*4+4),dst)]=S[p+"_V"][:,non]
        N["V"][j*4:j*4+4,32:32+k]=S[p+"_V"][:,lin]@dec
    return N
scale=1e-3
N=base(Q/scale)
ix=np.arange(32,48)
N["b_ih"][ix]=40
N["b_ih"][64+ix]=-40
N["W_ih"][128+ix]=scale*(Q.T@G[:,:8])
N["b_ih"][128+ix]=scale*(Q.T@G[:,8])
N["W_hh"][np.ix_(128+ix,ix)]=Q.T@L@Q
np.savez("/work/linear.npz",**N)
np.savez("/work/answer.npz",**N)
# Oversampled interpolation: select rows by pivoted QR, then determinant gain.
_,_,pivot=qr(Q.T,pivoting=True)
sel=list(pivot[:16])
while len(sel)<32:
    inv=np.linalg.inv(Q[sel].T@Q[sel])
    score=np.einsum("ij,jk,ik->i",Q,inv,Q)
    score[sel]=-np.inf
    sel.append(int(np.argmax(score)))
sel=np.array(sel)
decoder=Q@np.linalg.pinv(Q[sel])
N=base(decoder)
ix=np.arange(32,64)
N["b_ih"][ix]=np.log(r[sel]/(1-r[sel]))
N["b_ih"][64+ix]=np.log(z[sel]/(1-z[sel]))
N["W_ih"][128+ix]=wi[sel]
N["b_ih"][128+ix]=bi[sel]
N["b_hh"][128+ix]=bh[sel]
N["W_hh"][np.ix_(128+ix,ix)]=wh[sel]@decoder
Lred=np.diag(z[sel])+(1-z[sel])[:,None]*r[sel,None]*(wh[sel]@decoder)
print("Interpolation rows",sel)
print("Decoder norm",np.linalg.norm(decoder),"linearized spectral radius",max(abs(np.linalg.eigvals(Lred))))
print("Linear invariance residual",np.linalg.norm(Lred@Q[sel]-Q[sel]@(Q.T@L@Q)))
np.savez("/work/interpolated.npz",**N)
np.savez("/work/reduction.npz",Q=Q,selected=sel,decoder=decoder)

rng=np.random.default_rng(20261129)
X=np.zeros((64,256,8))
for i in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            X[i,t:min(t+length,256),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-a,a+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))*rng.choice([-1,1])/64
            b=a*rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(t+length,256),6]=a
            X[i,t:min(t+length,256),7]=b
            t+=length
        else:
            t+=1
np.save("/work/inputs.npy",X)
for k in range(16):
    np.save(f"/work/input_{k:02d}.npy",X[4*k:4*k+4])
print("Saved both candidates and 64 independent sequences.")
