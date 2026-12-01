# WHY: Compare analytic weight-space transformations, without using examples, outputs, or activations.
import numpy as np
D=np.load("/work/weights_head.npz")
V=D["fc2_w"]; b=D["fc2_b"]; R=D["redirect"]
U=V-V.mean(0)
A=(U[R[:,0]]+U[R[:,1]])/2
B=(U[R[:,0]]-U[R[:,1]])/2
G=B@B.T
e=np.linalg.eigvalsh(G)
print("pair-difference Gram eigenvalues:",np.round(e,4))
print("mean pair-difference squared norm:",np.trace(G)/10)
print("row sums:",np.round(U.sum(1),3))
print("pair-average row sums:",np.round(A.sum(1),3))
print("average squared norms:",np.round((A*A).sum(1),4))
print("pair-average Gram:\n",np.round(A@A.T,3))
for strength in [0.25,0.5,1.0]:
    # A ridge at this spectrum's mean provides a scale-invariant partial projection.
    lam=(1-strength)/strength*np.trace(G)/10
    P=A-(A@B.T)@np.linalg.solve(G+lam*np.eye(10),B)
    print("strength",strength,
          "retained_norm",np.round(np.linalg.norm(P,axis=1)/np.linalg.norm(A,axis=1),3),
          "cos_to_average",np.round(np.sum(P*A,axis=1)/np.linalg.norm(P,axis=1)/np.linalg.norm(A,axis=1),3))
# A tensor-to-tensor least squares diagnostic; not fitted to any network evaluations.
X=np.column_stack([np.ones(20),U.sum(1),(U*U).sum(1)])
coef=np.linalg.lstsq(X,b,rcond=None)[0]
print("bias vs tensor summaries coefficients:",np.round(coef,5),
      "residual norm:",np.linalg.norm(b-X@coef))
