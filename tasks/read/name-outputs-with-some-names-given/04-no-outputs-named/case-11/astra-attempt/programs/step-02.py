# WHY: Form weight-only connection products and inspect first-layer colour/texture filters.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=190)
A = {}
for i in (1,2,3,5,6):
    A[i] = np.asarray(W[f"conv{i}_w"]).sum(axis=(2,3))
A[4] = np.zeros((96,96))
v = np.asarray(W["conv4_w"]).sum(axis=(2,3))
for g in range(4):
    A[4][g*24:(g+1)*24,g*24:(g+1)*24] = v[g*24:(g+1)*24]
F = np.asarray(W["fc2_w"]); H = np.asarray(W["fc1_w"])
F = F-F.mean(axis=0,keepdims=True)
B = F@H
print("Head product cosine:\n", B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
# Signed channel connection products; these do not evaluate any input.
P = B@A[6]@A[5]@(np.eye(96)+A[4])@A[3]@A[2]
np.savez("/work/weight_products.npz", path=P, head=B)
K = np.asarray(W["conv1_w"])
dc = K.sum(axis=(2,3))
norm = np.linalg.norm(K.reshape(32,-1),axis=1)
spatial = K-K.mean(axis=(2,3),keepdims=True)
texture = np.linalg.norm(spatial.reshape(32,-1),axis=1)
print("conv1: id, DC[R,G,B], bias, norm, spatial-norm")
for k in range(32):
    print(k, dc[k], W["conv1_b"][k], norm[k], texture[k])
print("Signed connection colour products:\n", P@dc)
# Positive connection strengths, with per-layer row normalization.
def normalize(x):
    return x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
Q = F@normalize(np.maximum(H,0))
for i in (6,5,4,3,2):
    if i == 4:
        t = np.eye(96)+normalize(np.maximum(A[4],0))
    else:
        t = normalize(np.maximum(np.asarray(W[f"conv{i}_w"]),0).sum(axis=(2,3)))
    Q = Q@t
Q -= Q.mean(axis=0,keepdims=True)
print("Positive-path colour contrast:\n", Q@(dc/norm[:,None]))
print("Per-unit strongest signed conv1 path coefficients:")
for u in range(12):
    p = P[u]/np.maximum(norm,1e-12)
    ix = np.argsort(p)
    print(u,"positive",list(zip(ix[-5:].tolist(),p[ix[-5:]].round(3))),"negative",list(zip(ix[:5].tolist(),p[ix[:5]].round(3))))
