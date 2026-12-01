# WHY: Compute within-group, weight-only contrasts with several fixed connection summaries.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=170)
desc=np.load("/work/spectral_descriptors.npz")["desc"]
groups=[[0,3,4],[1,2,7],[5,6,8],[9,10,11]]
def conv_summary(k,kind):
    if kind=="signed": return k.sum((2,3))
    if kind=="positive": return np.maximum(k,0).sum((2,3))
    if kind=="square": return (k*k).sum((2,3))
    if kind=="positive_square": return (np.maximum(k,0)**2).sum((2,3))
    raise ValueError(kind)
def center(R): return R-R.mean(0,keepdims=True)
save={}
for kind in ["signed","positive","square","positive_square"]:
    for double in [False,True]:
        for clipped in ([False,True] if kind=="signed" else [False]):
            ks=[]
            F=W["fc1_w"].copy()
            if kind=="positive": F=np.maximum(F,0)
            if kind=="square": F=F*F
            if kind=="positive_square": F=np.maximum(F,0)**2
            ks.append(F)
            for l in [6,5,4,3,2]:
                K=conv_summary(W[f"conv{l}_w"],kind)
                if l==4:
                    T=np.zeros((96,96))
                    for o in range(96): T[o,o//24*24:(o//24+1)*24]=K[o]
                    K=T+np.eye(96)
                ks.append(K)
            ks=[K/np.maximum(np.linalg.norm(K,axis=1,keepdims=True),1e-12) for K in ks]
            mode=f"{kind}_double{double}_clip{clipped}"
            print("\n",mode)
            whole=np.zeros((12,32))
            for inds in groups:
                R=center(W["fc2_w"][inds])
                for K in ks:
                    if clipped: R=np.maximum(R,0)
                    if double: R=R-R.mean(1,keepdims=True)
                    R=center(R@K)
                    R/=max(np.sqrt(np.mean(R*R)),1e-12)
                R/=np.maximum(np.linalg.norm(R,axis=1,keepdims=True),1e-12)
                whole[inds]=R
                print("units",inds)
                print(np.round(R@desc,2))
                for u,r in zip(inds,R):
                    print(u,"top",np.argsort(-r)[:4],"bottom",np.argsort(r)[:4])
            save[mode]=whole
np.savez("/work/within_group.npz",**save)
