# WHY: Analyze the affine remainder and its rank using weight products and covariance-weighted decompositions.
import numpy as np
from scipy.linalg import svdvals, eigh
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"]); A=np.asarray(W["src_A"])
st=np.load("/work/stats.npz"); mu=st["mu"]; cov=st["cov"]
v,Q=eigh(cov); T=Q*np.sqrt(np.maximum(v,0))[None,:]
special=np.array([5,6,10,23,25,37,43,56,68,78,79,89])
core=np.array([6,10,25,43,68,89])
cancel=np.array([9,95,13,28,17,41,51,67,81,113])
for label,act in [("none",[]),("core6",core),("all12",special)]:
    L=0.5*(A@S + A[:,act]@S[act])
    print(label,"unweighted sv:",svdvals(L))
    print(label,"cov-weighted sv:",svdvals(L@T))
    print(label,"rank6 weight-summary RMS",np.linalg.norm(svdvals(L@T)[6:])/np.sqrt(12))
print("leave-one-special nonlinear; rank6 discarded RMS, unweighted 6th and 7th SV")
for i in special:
    act=special[special!=i]
    L=0.5*(A@S + A[:,act]@S[act])
    sv=svdvals(L)
    print(i,np.linalg.norm(svdvals(L@T)[6:])/np.sqrt(12),sv[5:7])
print("special rows, input weight norm, bias, output norm")
for i in special:
    print(i,np.linalg.norm(S[i]),b[i],np.linalg.norm(A[:,i]))
print("special W singular values",svdvals(S[special]))
print("core6 W singular values",svdvals(S[core]))
print("cov eigenvalues",v[::-1])
