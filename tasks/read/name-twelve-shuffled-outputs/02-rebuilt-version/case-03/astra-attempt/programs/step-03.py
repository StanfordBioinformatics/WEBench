# WHY: Derive class/filter associations solely from products of weights, using two stated channel-normalization mechanisms.
import numpy as np
from scipy.special import softmax
w=np.load("/work/original.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=190)
def normalize_rows(a):
    return a/np.maximum(np.sqrt((a*a).sum(tuple(range(1,a.ndim)),keepdims=True)),1e-12)
def group4(a):
    m=np.zeros((96,96))
    for g in range(4): m[24*g:24*(g+1),24*g:24*(g+1)]=a[24*g:24*(g+1)]
    return m
kernels=[w["conv%d_w"%i] for i in range(1,7)]
head=w["fc2_w"]-w["fc2_w"].mean(0)
results={}
for mode in ["signed","positive","positive_contrast"]:
    if mode=="signed":
        t=head@normalize_rows(w["fc1_w"])
        for l in range(6,1,-1):
            a=normalize_rows(kernels[l-1]).sum((2,3))
            if l==4: a=group4(a)+np.eye(96)
            # Column centering removes a common, non-class-specific pathway.
            a=a-a.mean(0,keepdims=True)
            t=t@a
            t=t/np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-12)
    else:
        t=np.maximum(head,0)
        t=t/t.sum(1,keepdims=True)
        a=np.maximum(w["fc1_w"],0); a=a/a.sum(1,keepdims=True)
        t=t@a
        for l in range(6,1,-1):
            a=np.maximum(kernels[l-1],0).sum((2,3))
            if l==4: a=group4(a)+np.eye(96)
            a=a/a.sum(1,keepdims=True)
            if mode=="positive_contrast":
                t=np.maximum(t-t.mean(0),0)
                t=t/np.maximum(t.sum(1,keepdims=True),1e-12)
            t=t@a
        t=t-t.mean(0)
        t=t/np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-12)
    results[mode]=t
    c1=kernels[0]
    sums=c1.sum((2,3))
    gray=c1.mean(1)
    energy=np.sqrt((gray**2).sum((1,2)))
    dc=gray.sum((1,2))
    print("\nMODE",mode)
    print("RGB filter-sum associations:\n",t@sums)
    print("luminance, gray energy, gray absDC, gray DC^2:\n",
          np.stack([t@dc,t@energy,t@abs(dc),t@(dc*dc)],1))
    print("top filters per unit")
    for i in range(12):
        idx=np.argsort(t[i])
        print(i,"+",idx[-7:][::-1],"-",idx[:7])
np.savez("/work/path_summaries.npz",**results)
print("\nFirst layer gray spatial filters:")
for i in range(32):
    print(i, "RGB",np.round(kernels[0][i].sum((1,2)),2),
          "\n",np.round(kernels[0][i].mean(0),2))
