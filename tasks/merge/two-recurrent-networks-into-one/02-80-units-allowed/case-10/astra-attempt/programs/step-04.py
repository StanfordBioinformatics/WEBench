# WHY: Construct the merged GRU by weight-only reachability alignment, retaining A exactly and transplanting B's nonlinear units.
import numpy as np
from scipy.linalg import svd
S=np.load("/work/sources.npz"); D=np.load("/work/derived.npz")
KA=D["A_K"]; KB=D["B_K"]
u,s,vt=svd(KA,full_matrices=False)
rank=15
P=(KB@vt[:rank].T/s[:rank])@u[:,:rank].T
LA=D["A_L"]; LB=D["B_L"]; NB=D["B_N"]
print("A reachability singular values near gap:",s[12:20])
print("map singular-value range:",np.linalg.svd(P,compute_uv=False)[[0,14]])
print("relative reachability mismatch:",np.linalg.norm(P@KA-KB)/np.linalg.norm(KB))
print("input mismatch:",np.linalg.norm(P@D["A_U"]-D["B_U"]))
print("bias mismatch:",np.linalg.norm(P@D["A_d"]-D["B_d"]))
print("reachable dynamical mismatch:",
      np.linalg.norm((P@D["A_M"]-D["B_M"]@P)@u[:,:rank]))
H=80
I=np.zeros((3,H,8)); R=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H)); V=np.zeros((8,H))
I[:,:64]=S["A_W_ih"].reshape(3,64,8)
R[:,:64,:64]=S["A_W_hh"].reshape(3,64,64)
bi[:,:64]=S["A_b_ih"].reshape(3,64)
bh[:,:64]=S["A_b_hh"].reshape(3,64)
V[:4,:64]=S["A_V"]
bn=np.arange(64,79)
IB=S["B_W_ih"].reshape(3,64,8); RB=S["B_W_hh"].reshape(3,64,64)
I[:,bn]=IB[:,NB]
bi[:,bn]=S["B_b_ih"].reshape(3,64)[:,NB]
bh[:,bn]=S["B_b_hh"].reshape(3,64)[:,NB]
for g in range(3):
    R[g][np.ix_(bn,LA)]=RB[g][np.ix_(NB,LB)]@P
    R[g][np.ix_(bn,bn)]=RB[g][np.ix_(NB,NB)]
V[4:,LA]=S["B_V"][:,LB]@P
V[4:,bn]=S["B_V"][:,NB]
out=dict(W_ih=I.reshape(240,8),W_hh=R.reshape(240,80),
         b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=np.r_[S["A_c"],S["B_c"]])
np.savez("/work/answer.npz",**out)
np.savez("/work/alignment.npz",P=P,Q_A=u[:,:rank])
# Algebraic input-domain envelopes of the linearized subsystem (not network runs).
for p in ["A","B"]:
    M=D[p+"_M"]; U=D[p+"_U"]; d=D[p+"_d"]
    power=np.eye(49); envelope=np.zeros(49)
    for k in range(512):
        envelope += np.sum(np.abs(power@U),axis=1)+np.abs(power@d)
        power=power@M
    print(p,"linearized all-domain |state| envelope min/median/max:",
          np.min(envelope),np.median(envelope),np.max(envelope))
print("Saved /work/answer.npz; maximum parameter magnitude:",
      max(np.max(np.abs(a)) for a in out.values()))
