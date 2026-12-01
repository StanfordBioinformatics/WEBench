# WHY: Compare source weight directions with covariance and sensor uncertainty.
# These are matrix decompositions and products, not network evaluations.
import numpy as np
D=np.load("/work/source.npz"); T=np.load("/work/sensor_posterior.npz")
P=D["P"]; H=np.linalg.inv(P); C=H@H.T
planes=D["planes"].astype(int)
W1=D["W1"]; W2=D["W2"]; W3=D["W3"]
G1=W1.T@W1
V=(W3-W3.mean(0))@W2@W1
G3=V.T@V
e,U=np.linalg.eigh(C)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("source covariance eigenvalues",e)
print("W1 squared norm along covariance eigenvectors",np.diag(U.T@G1@U))
print("centered W3 W2 W1 squared norm along covariance eigenvectors",np.diag(U.T@G3@U))
print("weight-product singular values",np.linalg.svd(V,compute_uv=False))
print("first-layer Gram",G1)
for b,ids in enumerate(planes):
    ev,uv=np.linalg.eigh(C[np.ix_(ids,ids)])
    q=np.zeros((12,2)); q[ids]=uv
    print("plane",b,"source eigenvalues",ev,
          "W1 energy minor/major",np.diag(q.T@G1@q),
          "product energy minor/major",np.diag(q.T@G3@q),
          "residual minor/major",np.diag(q.T@T["R"]@q))
print("posterior mean forward blocks")
for ids in planes:
    print(T["EA"][np.ix_(ids,ids)])
print("posterior mean inverse blocks")
for ids in planes:
    print(T["EQ"][np.ix_(ids,ids)])
