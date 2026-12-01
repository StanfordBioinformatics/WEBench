# WHY: Compare pairwise sensor moments and weight-derived sensitivities, without computing activations or outputs.
import numpy as np
S = np.load("/work/source.npz")
E = np.load("/work/evidence.npz")
C = E["C"]
D = E["deploy_x"]
V = np.cov(D, rowvar=False, bias=False)
planes = E["planes"].astype(int)
B = S["W1"] @ S["P"]
L = (S["W3"] - S["W3"].mean(axis=0)) @ S["W2"] @ B
np.set_printoptions(precision=5, suppress=True, linewidth=160)
for b, ix in enumerate(planes):
    cs = C[np.ix_(ix, ix)]
    vs = V[np.ix_(ix, ix)]
    e, u = np.linalg.eigh(cs)
    f, v = np.linalg.eigh(vs)
    angle = np.arctan2(v[1,1], v[0,1]) - np.arctan2(u[1,1], u[0,1])
    angle = (angle + np.pi/2) % np.pi - np.pi/2
    print("pair", b, ix)
    print(" C", cs, " V", vs)
    print(" eigenvalues", e, f, "angle estimate degrees", angle*180/np.pi)
    print(" raw first-layer sensitivity along source axes", np.linalg.norm(B[:,ix] @ u,axis=0))
    print(" standardized first-layer sensitivity", np.linalg.norm(B[:,ix] @ u,axis=0)*np.sqrt(e))
    print(" linear weight-product sensitivity", np.linalg.norm(L[:,ix] @ u,axis=0))
print("W1 singular values", np.linalg.svd(S["W1"],compute_uv=False))
print("W2 singular values", np.linalg.svd(S["W2"],compute_uv=False))
print("W3 singular values", np.linalg.svd(S["W3"],compute_uv=False))
print("b1", S["b1"])
print("b2", S["b2"])
print("b3", S["b3"])
print("W1 column norms", np.linalg.norm(S["W1"],axis=0))
print("W3 row norms", np.linalg.norm(S["W3"],axis=1))
print("linear centered product singular values", np.linalg.svd(L,compute_uv=False))
