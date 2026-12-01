# WHY: Analyze covariance geometry and weight-only sensitivity; no input is passed through a network.
import numpy as np
D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
C,S,m=M["C"],M["S"],M["m"]
planes=D["planes"].astype(int)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("P symmetry error",np.linalg.norm(D["P"]-D["P"].T))
for b,ix in enumerate(planes):
    c=C[np.ix_(ix,ix)]; s=S[np.ix_(ix,ix)]
    ev,U=np.linalg.eigh(c); fv,V=np.linalg.eigh(s)
    a=np.arctan2(U[1,-1],U[0,-1]); t=np.arctan2(V[1,-1],V[0,-1])
    da=(t-a+np.pi/2)%np.pi-np.pi/2
    print("plane",b,"indices",ix,"source eigenvalues",ev,"sample eigenvalues",fv)
    print("principal-axis rotation degrees",np.degrees(da),
          "trace gain",np.sqrt(np.trace(s)/np.trace(c)))
    print("source mean",D["mu"][ix],"deployment mean",m[ix])
for key in ("W1","W2","W3"):
    print(key,"singular values",np.linalg.svd(D[key],compute_uv=False))
F=D["W1"]@D["P"]
print("first-layer input weight norms:",np.linalg.norm(F,axis=0))
print("whitened first-layer column norms:",np.linalg.norm(D["W1"],axis=0))
# A weight-path energy diagnostic, not a network evaluation.
Q=(D["W3"]**2)@(D["W2"]**2)@(D["W1"]**2)
print("squared-path energy by whitened coordinate:",Q.sum(axis=0))
print("W1 biases",D["b1"])
print("W3 row norms",np.linalg.norm(D["W3"],axis=1))
