# WHY: Compare class-weight geometry and weight-only backward paths to early filters.
import numpy as np
w=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def cos(a):
    a=a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-12)
    return a@a.T
F=w["fc2_w"]
H=F@w["fc1_w"]
print("fc2 bias",w["fc2_b"])
print("fc2 norms",np.linalg.norm(F,axis=1))
print("fc2 cosine\n",cos(F))
print("fc2@fc1 cosine\n",cos(H))
print("fc1 bias quantiles",np.quantile(w["fc1_b"],[0,.25,.5,.75,1]))
K={}
for i in range(1,7):
    a=w[f"conv{i}_w"].sum(axis=(2,3))
    if i==4:
        b=np.zeros((96,96))
        for g in range(4): b[24*g:24*(g+1),24*g:24*(g+1)]=a[24*g:24*(g+1)]
        a=np.eye(96)+b
    K[i]=a
first=w["conv1_w"].sum((2,3))
print("First-layer DC RGB vectors and bias:")
for i,(x,b) in enumerate(zip(first,w["conv1_b"])):
    print(i,x,round(float(b),3))
out={}
for mode in ("signed","positive","centered_positive"):
    D=F-F.mean(0)
    if mode!="signed": D=np.maximum(D,0)
    D=D@w["fc1_w"]
    if mode!="signed": D=np.maximum(D,0)
    for i in (6,5,4,3,2):
        D=D@K[i]
        if mode=="centered_positive": D-=D.mean(0)
        if mode!="signed": D=np.maximum(D,0)
    out[mode]=D
    print(mode,"RGB projection\n",D@first)
    print(mode,"top first-layer channels")
    for j,row in enumerate(D):
        ix=np.argsort(row)[-8:][::-1]
        print(j,list(zip(ix.tolist(),np.round(row[ix],3).tolist())))
np.savez("/work/paths.npz",**out)
