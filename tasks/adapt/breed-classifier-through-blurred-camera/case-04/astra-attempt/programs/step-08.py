# WHY: Diagnose feasibility of the proposed weight-norm constraint using only saved kernel Gram matrices.
import numpy as np
from scipy.linalg import solve

S=np.load("/work/source_weights.npz")
P=np.load("/work/second_projection.npz")
w=S["conv2_w"].reshape(64,32,15)
v=P["weights"].reshape(64,32,15)
G=P["G"]; T=P["T"]; Q=P["Q"]; lam=float(P["lambda_anchor"])
GG=np.array([a+lam*np.diag(np.diag(a)) for a in G])
TT=np.array([a+lam*np.diag(np.diag(a)) for a in T])
base=np.empty_like(v)
for c in range(32):
    GI=solve(GG[c],Q.T,assume_a="pos")
    U=GI@np.linalg.inv(Q@GI)
    base[:,c,:]=w[:,c,:]@(U@Q).T
def norm(a,K):
    return np.einsum("oci,cij,ocj->o",a,K,a,optimize=True)
target=norm(w,TT); current=norm(v,GG); minimum=norm(base,GG)
print("Number infeasible:",int(np.sum(minimum>=target)))
print("Minimum squared norm / target: min/median/max",
      (minimum/target).min(),np.median(minimum/target),(minimum/target).max())
print("Current squared norm / target: min/median/max",
      (current/target).min(),np.median(current/target),(current/target).max())
print("Current aggregate norm ratio:",np.sqrt(current.sum()/target.sum()))
print("Relative minimum-norm weight departure:",
      np.linalg.norm(base-w)/np.linalg.norm(w))
