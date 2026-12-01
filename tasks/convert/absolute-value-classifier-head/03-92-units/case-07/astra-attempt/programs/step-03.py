# WHY: Analyze sign-insensitive weight clusters, algebraic affine remainders, and covariance-scaled weight errors only.
import numpy as np
from scipy.spatial.distance import pdist,squareform
Z=np.load("/work/source_stats.npz")
S,b,A,c,lo,hi,mu,cov=[Z[k] for k in ["S","b","A","c","lo","hi","mu","cov"]]
G=np.load("/work/geometry.npz"); R=G["R"]; F=G["F"]; fn=G["fn"]; M=G["M"]; sd=G["sd"]
P=np.column_stack([S,b]); pn=np.linalg.norm(P,axis=1); U=P/pn[:,None]
cos=U@U.T; D=np.sqrt(np.maximum(0,2-2*np.abs(cos))); np.fill_diagonal(D,np.inf)
pairs=sorted((D[i,j],i,j) for i in range(128) for j in range(i+1,128) if D[i,j]<.08)
print("all +/- pairs",len(pairs))
for dist,i,j in pairs:
    sign=np.sign(cos[i,j]); oi=A[:,i]*pn[i]; oj=A[:,j]*pn[j]
    print(i,j,"sign",int(sign),"distance",round(dist,6),
          "output cos",round(oi@oj/np.linalg.norm(oi)/np.linalg.norm(oj),5),
          "combined output magnitude",round(np.linalg.norm(oi+oj),6),
          "moment angle",round(np.linalg.norm(F[i]/fn[i]-sign*F[j]/fn[j]),6))
aff=np.array([13,16,27,35,42,44,49,66,69,102,106,110])
neg=np.array([15,72,74,76,89,104,119])
L=.5*A@S+A[:,aff]@S[aff]/2-A[:,neg]@S[neg]/2
print("affine singular values after linearizing affine/dead candidates:")
print(np.linalg.svd(L@R,compute_uv=False))
print("normed per-output discarded linear tail RMS at ranks 8..12")
sv=np.linalg.svd(L@R,compute_uv=False)
for rank in range(8,13): print(rank,np.linalg.norm(sv[rank:])/np.sqrt(12))
print("one-dimensional ellipsoidal deviation bounds (vector-output norms)")
for i in np.r_[aff,neg]:
    a=np.linalg.norm(A[:,i])
    print(i,"standardized margin",round(abs(M[i])/sd[i],3),"a*sd",round(a*sd[i],4),
          "r=2,3,4,5",np.round(a*np.maximum(np.arange(2,6)*sd[i]-abs(M[i]),0),5))
np.savez("/work/groups.npz",pairs=np.array(pairs),aff=aff,neg=neg)
# Save calibration vectors unchanged for future permitted EXECUTE calls.
np.save("/work/calibration.npy",np.asarray(W["calibration"]))
