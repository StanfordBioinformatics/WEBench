# WHY: Compute weight-only backprojections and colour/texture summaries; no image or activation is evaluated.
import numpy as np
F=np.asarray(W["fc2_w"])
P=F@W["fc1_w"]
C={}
C[6]=P.copy()
for i in (6,5):
    A=W[f"conv{i}_w"].sum(axis=(2,3))
    P=P@A
    C[i-1]=P.copy()
A=np.zeros((96,96))
for g in range(4):
    A[g*24:(g+1)*24,g*24:(g+1)*24]=W["conv4_w"][g*24:(g+1)*24].sum((2,3))
P=P@(np.eye(96)+A)
C[3]=P.copy()
for i in (3,2):
    P=P@W[f"conv{i}_w"].sum((2,3))
    C[i-1]=P.copy()
K=W["conv1_w"]
dc=K.sum((2,3))
print("First-filter RGB spatial sums:")
print(np.round(dc,2))
print("First-filter norms:",np.round(np.linalg.norm(K.reshape(32,-1),axis=1),2))
print("Signed class backprojection to RGB DC:")
D=P@dc
print(np.round(D,3))
print("Row-centred contrasts:")
print(np.round(D-D.mean(axis=0),3))
print("Dominant first-filter coefficients by class:")
for j in range(8):
    order=np.argsort(-np.abs(P[j]))[:8]
    print(j,[(int(i),round(float(P[j,i]),3)) for i in order])
for layer,p in C.items():
    p=p-p.mean(0)
    q=p/np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-15)
    print("Backprojection cosine, layer",layer,"\n",np.round(q@q.T,2))
np.savez("/work/backprojections.npz",**{f"layer{i}":p for i,p in C.items()})
