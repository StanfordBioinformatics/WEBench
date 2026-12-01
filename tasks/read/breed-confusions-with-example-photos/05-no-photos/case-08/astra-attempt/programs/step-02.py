# WHY: Analyze head geometry and weight-path associations; no input or hidden activation is computed.
import numpy as np
D = np.load("/work/source_weights.npz")
np.set_printoptions(precision=3, suppress=True, linewidth=150)

def cosine(a):
    g = a @ a.T
    return g / np.maximum(np.sqrt(np.outer(np.diag(g),np.diag(g))), 1e-15)
F = D["fc2_w"]
H = F @ D["fc1_w"]
for name, a in [("fc2 centered", F-F.mean(0)),
                ("fc2*fc1", H),
                ("fc2*fc1 centered", H-H.mean(0)),
                ("positive fc2", np.maximum(F,0))]:
    print(name, "norms",np.linalg.norm(a,axis=1))
    print(cosine(a))
print("fc1 singular values:", np.linalg.svd(D["fc1_w"], compute_uv=False)[:20])

T = {}
for i in (1,2,3,5,6):
    T[i] = D[f"conv{i}_w"].sum(axis=(2,3))
T[4] = np.eye(96)
for g in range(4):
    T[4][24*g:24*(g+1),24*g:24*(g+1)] += D["conv4_w"][24*g:24*(g+1)].sum(axis=(2,3))
P=H.copy()
for i in (6,5,4,3,2):
    P=P@T[i]
print("Signed weight-path RGB association:\n", P@T[1])
print("conv1 RGB DC filter weights:\n", T[1])
print("conv1 filter norms:", np.linalg.norm(D["conv1_w"].reshape(32,-1),axis=1))
print("Signed weight-path association to conv1 channels:\n", P)
print("Top positive fc2 coordinates")
for u in range(8):
    ind=np.argsort(F[u])[-12:][::-1]
    print(u,list(zip(ind.tolist(),np.round(F[u,ind],3).tolist())))
np.savez("/work/weight_geometry.npz", H=H, P=P, **{f"T{k}":v for k,v in T.items()})
