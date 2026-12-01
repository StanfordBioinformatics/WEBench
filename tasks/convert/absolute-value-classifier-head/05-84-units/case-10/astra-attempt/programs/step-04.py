# WHY: Use weight products and covariance-weighted singular values to assess the affine term in ReLU-to-absolute conversion.
import numpy as np
S=W["src_W"]; b=W["src_b"]; A=W["src_A"]
mom=np.load("/work/moments.npz"); cov=mom["cov"]; mu=mom["mu"]
ev,Q=np.linalg.eigh(cov)
R=Q*np.sqrt(np.maximum(ev,0))[None,:]
print("covariance eigenvalues, descending:",ev[::-1])
pos=np.array([3,14,22,42,71,74,82,93,98,105,112,120])
dead=np.array([16,38,67])
cancel=np.array([0,33,9,123,28,90,73,94])
mask=np.ones(128,bool); mask[pos]=False; mask[cancel]=False
sets={
"half total":.5*A@S,
"convert with 12 positive units":.5*A@S+.5*A[:,pos]@S[pos],
"exclude cancels, positive affine":.5*A[:,mask]@S[mask]+A[:,pos]@S[pos],
"also drop three negative units":.5*A[:,mask & ~np.isin(np.arange(128),dead)]@S[mask & ~np.isin(np.arange(128),dead)]+A[:,pos]@S[pos]
}
for name,L in sets.items():
    print(name)
    print("singular values:",np.linalg.svd(L,compute_uv=False))
    print("covariance weighted:",np.linalg.svd(L@R,compute_uv=False))
print("highbias output sv",np.linalg.svd(A[:,pos],compute_uv=False))
print("highbias rows input norms",np.linalg.norm(S[pos],axis=1))
print("highbias output norms",np.linalg.norm(A[:,pos],axis=0))
print("highbias output cos:")
An=A[:,pos]/np.linalg.norm(A[:,pos],axis=0)
print(np.round(An.T@An,3))
