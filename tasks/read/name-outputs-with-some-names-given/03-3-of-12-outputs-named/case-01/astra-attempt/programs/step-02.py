# WHY: Compare weight-derived feature directions and first-layer filter statistics; no inputs or activations are computed.
import numpy as np
W=np.load("/work/weights_copy.npz")
A=W["fc2_w"].copy()
def report(X,label):
    X=X-X.mean(axis=0)
    C=X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
    print(label, "\n",np.round(C,2))
report(A@W["fc1_w"],"fc2 @ fc1 cosine")
report(np.maximum(A,0)@np.maximum(W["fc1_w"],0),"positive head product, centered cosine")
print("First-layer filter attributes: id, bias, norm, RGB DC, spatial-contrast fraction")
K=W["conv1_w"]
for i in range(32):
    k=K[i]
    dc=k.sum(axis=(1,2))
    frac=np.linalg.norm(k-k.mean(axis=(1,2),keepdims=True))/np.linalg.norm(k)
    print(i,round(W["conv1_b"][i],2),round(np.linalg.norm(k),2),np.round(dc,2),round(frac,2))
# Weight maps from each downstream channel to upstream channels, summing spatial kernels.
maps=[]
for l in range(6,1,-1):
    k=W[f"conv{l}_w"]
    if l==4:
        m=np.zeros((96,96))
        for g in range(4):
            m[g*24:(g+1)*24,g*24:(g+1)*24]=k[g*24:(g+1)*24].sum((2,3))
        m+=np.eye(96)
    else: m=k.sum((2,3))
    maps.append(m)
T=A@W["fc1_w"]
for l,m in zip(range(6,1,-1),maps):
    T=T@m
    report(T,f"signed product through conv{l}")
np.savez("/work/linear_directions.npz",to_conv1=T)
