# WHY: Inspect weight alignments and affine mean/variance summaries; no per-example activations are computed.
import numpy as np
z=np.load("/work/source_arrays.npz")
W0,b,A=z["src_W"],z["src_b"],z["src_A"]
B=np.column_stack([W0,b])
r=np.linalg.norm(B,axis=1)
U=B/r[:,None]
G=U@U.T
np.fill_diagonal(G,0)
near=np.argmax(abs(G),axis=1)
mu=z["calibration"].mean(axis=0)
cov=np.cov(z["calibration"],rowvar=False,bias=True)
m=W0@mu+b
s=np.sqrt(np.maximum(np.einsum("ik,kl,il->i",W0,cov,W0),0))
an=np.linalg.norm(A,axis=0)
print(" ID  ||W||     bias    ||A||  B*A      mean      sd    mean/sd  neighbor cos       A-cos")
for i in range(128):
    j=near[i]
    ac=A[:,i]@A[:,j]/(an[i]*an[j])
    print(f"{i:3} {np.linalg.norm(W0[i]):8.4f} {b[i]:8.3f} {an[i]:8.4f} {r[i]*an[i]:8.4f} {m[i]:9.4f} {s[i]:8.4f} {m[i]/s[i]:9.3f} {j:3} {G[i,j]: .7f} {ac: .6f}")
print("Affine singular values:", np.linalg.svd(A@W0,compute_uv=False))
print("Output singular values:", np.linalg.svd(A,compute_uv=False))
print("Feature covariance eigenvalues:", np.linalg.eigvalsh(cov)[::8])
np.savez("/work/summaries.npz",mean=mu,cov=cov,premean=m,presd=s)
