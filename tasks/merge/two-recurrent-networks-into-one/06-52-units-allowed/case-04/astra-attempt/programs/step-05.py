# WHY: Build a weight-derived shared linear realization, retain nonlinear units, and generate inputs for EXECUTE only.
import numpy as np
import scipy.linalg as la
from pathlib import Path
a=np.load("/work/linear_A.npz"); b=np.load("/work/linear_B.npz")
M=la.block_diag(a["M"],b["M"])
U=np.vstack((a["U"],b["U"])); d=np.r_[a["d"],b["d"]]
D=np.column_stack((U,d))
P=la.solve_discrete_lyapunov(M,D@D.T)
ev,Q=la.eigh((P+P.T)/2)
ix=np.argsort(ev)[::-1]; ev=ev[ix]; Q=Q[:,ix]
print("joint controllability eigenvalues",ev[:30])
R=Q[:,:15]
Mr=R.T@M@R; Ur=R.T@U; dr=R.T@d
print("relative invariant residual",la.norm(M@R-R@Mr)/la.norm(M@R))
print("relative input residual",la.norm(D-R@(R.T@D))/la.norm(D))
H=52; scale=0.01
out=dict(W_ih=np.zeros((3*H,8)),W_hh=np.zeros((3*H,H)),
         b_ih=np.zeros(3*H),b_hh=np.zeros(3*H),V=np.zeros((8,H)),
         c=np.r_[W["A_c"],W["B_c"]].astype(np.float64))
wi=out["W_ih"].reshape(3,H,8); wh=out["W_hh"].reshape(3,H,H)
bi=out["b_ih"].reshape(3,H)
bi[0,:15]=40; bi[1,:15]=-40
wi[2,:15]=scale*Ur; wh[2,:15,:15]=Mr; bi[2,:15]=scale*dr
offset=15; rowoff=0; loff=0
for p,lin in [("A",a),("B",b)]:
    L=lin["L"]; N=lin["N"]; k=len(N); idx=np.arange(offset,offset+k)
    Rp=R[loff:loff+len(L)]/scale
    swi=W[p+"_W_ih"].reshape(3,64,8); swh=W[p+"_W_hh"].reshape(3,64,64)
    sbi=W[p+"_b_ih"].reshape(3,64); sbh=W[p+"_b_hh"].reshape(3,64)
    for g in range(3):
        wi[g,idx]=swi[g,N]
        wh[g][np.ix_(idx,np.arange(15))]=swh[g][np.ix_(N,L)]@Rp
        wh[g][np.ix_(idx,idx)]=swh[g][np.ix_(N,N)]
        out["b_ih"].reshape(3,H)[g,idx]=sbi[g,N]
        out["b_hh"].reshape(3,H)[g,idx]=sbh[g,N]
    out["V"][rowoff:rowoff+4,:15]=W[p+"_V"][:,L]@Rp
    out["V"][rowoff:rowoff+4,idx]=W[p+"_V"][:,N]
    offset+=k; rowoff+=4; loff+=len(L)
np.savez("/work/shared15.npz",**out)
np.savez("/work/answer.npz",**out)
np.savez("/work/shared_basis.npz",R=R,M=Mr,U=Ur,d=dr,scale=scale)
# Generate independent sequences from the public law; no networks run here.
rng=np.random.default_rng(731905)
X=np.zeros((64,256,8),dtype=np.float64)
for x in X:
    for c in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            x[t:min(256,t+length),c]=rng.integers(-64,65)/64
            t+=length
    for c in range(3,6):
        amp=int(rng.integers(16,65))
        x[:,c]=rng.integers(-amp,amp+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            amp=rng.choice([-1,1])*rng.integers(32,65)/64
            mode=rng.choice([1,-1,0],p=[.5,.25,.25])
            x[t:min(t+length,256),6]=amp
            x[t:min(t+length,256),7]=mode*amp
            t+=length
        else:
            t+=1
np.save("/work/inputs64.npy",X)
for j in range(16):
    np.save(f"/work/inputs4_{j:02d}.npy",X[4*j:4*j+4])
print("saved candidate; active units",offset,"max weight",max(np.max(np.abs(v)) for v in out.values()))
