# WHY: Compare source and deployment plane moments and inspect weight geometry, without computing activations.
import numpy as np
D = np.load("/work/source_arrays.npz")
C = np.load("/work/source_cov.npy")
X = D["deploy_x"]
m = X.mean(0)
S = (X-m).T@(X-m)/len(X)
planes = D["planes"].astype(int)
F = D["W1"] @ D["P"]
print("first-layer singular values", np.linalg.svd(D["W1"], compute_uv=False))
print("second-layer singular values", np.linalg.svd(D["W2"], compute_uv=False))
print("output-layer singular values", np.linalg.svd(D["W3"], compute_uv=False))
for b,ix in enumerate(planes):
    cb=C[np.ix_(ix,ix)]
    sb=S[np.ix_(ix,ix)]
    ec,uc=np.linalg.eigh(cb)
    es,us=np.linalg.eigh(sb)
    a=np.arctan2(us[1,-1],us[0,-1])-np.arctan2(uc[1,-1],uc[0,-1])
    a=(a+np.pi/2)%np.pi-np.pi/2
    print("\nplane",b,ix)
    print("source mean",D["mu"][ix],"deployment mean",m[ix])
    print("source eig",ec,"deployment eig",es,"axis rotation deg",a*180/np.pi)
    print("source eigvectors",uc)
    print("raw first-layer sensitivity along axes",np.linalg.norm(F[:,ix]@uc,axis=0))
    print("variance-weighted sensitivity",np.linalg.norm(F[:,ix]@uc,axis=0)*np.sqrt(ec))
np.savez("/work/moments.npz", m=m, S=S, n=np.float64(len(X)))
