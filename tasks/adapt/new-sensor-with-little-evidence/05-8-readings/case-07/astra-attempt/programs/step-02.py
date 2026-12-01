# WHY: Analyze covariance geometry and weight-only directional sensitivity; no classifier inputs or activations are evaluated.
import numpy as np
D=np.load("/work/inputs.npz"); M=np.load("/work/moments.npz")
C=M["C"]; S=M["S"]; m=M["m"]; mu=D["mu"]; pairs=D["planes"].astype(int)
F=D["W1"]@D["P"]
K=D["W3"]@D["W2"]@D["W1"]@D["P"]
np.set_printoptions(precision=5,suppress=True)
for b,ij in enumerate(pairs):
    c=C[np.ix_(ij,ij)]; s=S[np.ix_(ij,ij)]
    ec,uc=np.linalg.eigh(c); es,us=np.linalg.eigh(s)
    a=np.arctan2(uc[1,-1],uc[0,-1]); ap=np.arctan2(us[1,-1],us[0,-1])
    diff=(ap-a+np.pi/2)%np.pi-np.pi/2
    print("\npair",b,ij)
    print("mu, mean",mu[ij],m[ij])
    print("C",c,"S",s,sep="\n")
    print("eigenvalues",ec,es,"naive angle",diff,"gain",np.sqrt(np.trace(s)/np.trace(c)))
    print("W1 raw sensitivity eigaxes",np.linalg.norm(F[:,ij]@uc,axis=0))
    print("linear path sensitivity eigaxes",np.linalg.norm(K[:,ij]@uc,axis=0))
print("\nlinear-path singular values",np.linalg.svd(K,compute_uv=False))
print("b1",D["b1"])
print("b3",D["b3"])
print("W3 row norms",np.linalg.norm(D["W3"],axis=1))
print("linear-path row Gram\n",K@C@K.T)
