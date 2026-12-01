# WHY: Complete kernel-norm preservation and write the final 17-array network without behavior-based fitting.
import numpy as np
from scipy.linalg import solve

S=np.load("/work/source_weights.npz")
P=np.load("/work/second_projection.npz")
w=S["conv2_w"].reshape(64,32,15)
v=P["weights"].reshape(64,32,15)
G=P["G"]; T=P["T"]; Q=P["Q"]
lam=float(P["lambda_anchor"])
GG=np.array([a+lam*np.diag(np.diag(a)) for a in G])
TT=np.array([a+lam*np.diag(np.diag(a)) for a in T])
base=np.empty_like(v)
for c in range(32):
    GI=solve(GG[c],Q.T,assume_a="pos")
    U=GI@np.linalg.inv(Q@GI)
    base[:,c,:]=w[:,c,:]@(U@Q).T
z=v-base
def norms(a,K):
    return np.einsum("oci,cij,ocj->o",a,K,a,optimize=True)
target=norms(w,TT)
minimum=norms(base,GG)
remaining=norms(z,GG)
assert np.all(target > minimum)
factors=np.sqrt((target-minimum)/remaining)
vn=base+factors[:,None,None]*z
print("Second-layer normalization factors: min/median/max",
      factors.min(),np.median(factors),factors.max())
print("Maximum relative norm error:",
      np.max(abs(norms(vn,GG)/target-1)))
print("Second-layer constraint error:",np.max(abs((vn-w)@Q.T)))
print("Final relative conv2 weight change:",np.linalg.norm(vn-w)/np.linalg.norm(w))

answer={name:np.array(S[name],dtype=np.float64,copy=True) for name in S.files}
answer["conv1_w"]=np.array(np.load("/work/first_projection_6.npz")["weights"],dtype=np.float64)
answer["conv2_w"]=np.array(vn.reshape(S["conv2_w"].shape),dtype=np.float64)
assert len(answer)==17
for name,a in answer.items():
    assert a.dtype==np.float64 and a.shape==S[name].shape
    assert np.isfinite(a).all() and np.max(abs(a)) <= 1e6
    print(name,a.shape,"changed",not np.array_equal(a,S[name]),"max_abs",float(abs(a).max()))
np.savez("/work/answer.npz",**answer)
