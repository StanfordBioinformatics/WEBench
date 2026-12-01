# WHY: Compute balanced positive-weight path associations, removing common channel gain using matrix scaling only.
import numpy as np
D=np.load("/work/source_weights.npz")
A=np.load("/work/polar_paths.npz")
stats=A["stats"]
rgb=D["conv1_w"].sum(axis=(2,3))
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def expand4(a):
    z=np.zeros((96,96))
    for g in range(4):z[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
    return z
def balance(m):
    m=m.copy()+1e-10
    for _ in range(100):
        m/=m.sum(axis=1,keepdims=True)
        m/=m.sum(axis=0,keepdims=True)
    return m/m.sum(axis=1,keepdims=True)
F=D["fc2_w"].copy()
F-=F.mean(axis=0,keepdims=True)
F-=F.mean(axis=1,keepdims=True)
saved={}
for mode in ("dc","elementwise","squared"):
    for balanced in (False,True):
        mats=[np.maximum(D["fc1_w"],0)]
        for l in (6,5,4,3,2):
            w=D[f"conv{l}_w"]
            if mode=="dc":m=np.maximum(w.sum((2,3)),0)
            elif mode=="elementwise":m=np.maximum(w,0).sum((2,3))
            else:m=(np.maximum(w,0)**2).sum((2,3))
            if l==4:m=expand4(m)+np.eye(96)
            mats.append(m)
        p=F.copy()
        for m in mats:
            if balanced:m=balance(m)
            else:m=m/np.maximum(m.sum(axis=1,keepdims=True),1e-12)
            p=p@m
            p-=p.mean(axis=0,keepdims=True)
            p-=p.mean(axis=1,keepdims=True)
            p/=np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-12)
        saved[f"{mode}_{balanced}"]=p
        print("\n",mode,"balanced",balanced,"[luminance,warmth,magenta,spatial-filter energy]")
        print(np.round(p@stats,2))
        print("RGB pinv alignment",np.round(p@np.linalg.pinv(rgb.T),2))
np.savez("/work/balanced_paths.npz",**saved)
