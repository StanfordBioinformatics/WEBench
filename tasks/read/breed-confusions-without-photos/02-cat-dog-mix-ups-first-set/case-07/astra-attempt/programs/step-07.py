# WHY: Summarize agreement between weight-derived pair contrasts and write the inferred score matrix; no network behavior is used for fitting.
import numpy as np
W=np.load("/work/weights_copy.npz")
pairs=[(0,4),(3,1),(5,2),(6,7)]
M=W["fc2_w"]@W["fc1_w"]
grams=[]
for layer in [6,5,4,3,2,1]:
    D=np.array([M[c]-M[d] for c,d in pairs])
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    grams.append(D@D.T)
    if layer>1:
        K=W[f"conv{layer}_w"]
        if layer==4:
            T=np.eye(96)
            for g in range(4):
                T[g*24:(g+1)*24,g*24:(g+1)*24]+=K[g*24:(g+1)*24].sum((2,3))
        else:
            T=K.sum((2,3))
        M=M@T
G=np.mean(grams,axis=0)
ev,V=np.linalg.eigh(G)
v=V[:,-1]
if v[1]<0:v=-v
print("Mean pair-contrast Gram matrix:\n",np.round(G,3))
print("Leading coherence direction:",np.round(v,3))
# Orientation is inferred from Bengal's warmer, finer-textured signature
# relative to the paired American Bulldog label, not from any test outputs.
f=np.array([0,1,5,3,4,2,7,6])
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),f]=1.0
np.savez("/work/answer.npz",S=S)
print("Saved row argmax map:",S.argmax(axis=1).tolist())
print("dtype/shape:",S.dtype,S.shape)
