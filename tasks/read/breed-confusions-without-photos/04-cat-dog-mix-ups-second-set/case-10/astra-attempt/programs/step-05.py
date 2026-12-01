# WHY: Repeat the weight-only backprojection analysis using writable copies, leaving W untouched.
import numpy as np
from scipy.special import ndtr
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.array(W["fc2_w"],copy=True); A-=A.mean(axis=0)
F=np.asarray(W["fc1_w"])
M={}
for i in range(2,7):
    t=np.asarray(W[f"conv{i}_w"]).sum(axis=(2,3))
    if i==4:
        full=np.zeros((96,96))
        for g in range(4): full[24*g:24*(g+1),24*g:24*(g+1)]=t[24*g:24*(g+1)]
        t=full
    M[i]=t
v=np.asarray(W["conv1_w"])
dc=v.sum(axis=(2,3))
sp=v-v.mean(axis=(2,3),keepdims=True)
e=np.sqrt((sp**2).sum(axis=(1,2,3)))
n=np.sqrt((v**2).sum(axis=(1,2,3)))
feat=np.column_stack([dc, np.linalg.norm(dc,axis=1),e,n])
variants={}
for kind in ["signed","positive","positive_centered","bias_weighted","row_normalized"]:
    C=A.copy()
    if kind.startswith("positive"): C=np.maximum(C,0)
    C=C@F
    for i in range(6,1,-1):
        if kind.startswith("positive"): C=np.maximum(C,0)
        if kind=="bias_weighted":
            b=np.asarray(W[f"conv{i}_b"])
            C=C*ndtr(b)[None,:]
        T=M[i].copy()
        if kind=="row_normalized":
            norms=np.linalg.norm(np.asarray(W[f"conv{i}_w"]).reshape(len(T),-1),axis=1)
            T=T/np.maximum(norms[:,None],1e-12)
        if i==4: T=np.eye(96)+0.5*T
        C=C@T
        if kind=="positive_centered": C-=C.mean(axis=0)
    C-=C.mean(axis=0)
    variants[kind]=C
    Z=C/np.linalg.norm(C,axis=1,keepdims=True)
    print("\n",kind)
    print("RGB-sum / DC magnitude / spatial norm / full norm projections")
    print(Z@feat)
    print("largest associated conv1 filters")
    for j in range(8): print(j,np.argsort(C[j])[-6:][::-1],np.round(np.sort(C[j])[-6:][::-1],2))
print("\nSelected conv1 luminance spatial filters (RGB sum)")
for i in [1,6,11,13,14,20,21,22,24,26]:
    print(i,np.round(v[i].sum(axis=0),2))
np.savez("/work/early_backprojections.npz",**variants)
