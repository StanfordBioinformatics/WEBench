# WHY: Compare output corrections using only cross-layer Gram matrices, and estimate geometric offset scales.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
C=np.asarray(W["conv6_w"]).reshape(128,-1)
src=np.array([0,4,5,6,8,11]); target=np.array([3,9]); safe=np.array([1,2,7,10])
H=np.eye(12)-np.ones((12,12))/12
u,s,v=np.linalg.svd(A,full_matrices=False)
P=u[:,:10]@u[:,:10].T
r=(B[target].mean(0)-B[src].mean(0))@(np.eye(128)-P)
rp=np.maximum(r,0)
cu,cs,_=np.linalg.svd(C,full_matrices=False)
As=A@cu[:,:10]
Gs={"full":A@A.T,"signal":As@As.T,"centered":(A-A.mean(1,keepdims=True))@(A-A.mean(1,keepdims=True)).T}
mask=~np.eye(128,dtype=bool)
def score(Bx,G):
    F=Bx.T@H@Bx
    return np.sum(F[mask]*G[mask])/np.sqrt(np.sum(F[mask]**2)*np.sum(G[mask]**2))
def mod(x,p,demix=False):
    T=B.copy()
    T[src]+=x[0]*p
    T[target]+=x[1]*p
    if demix:
        # Restore source-row contrast and subtract a fraction of transferred group contrast from each target.
        base=T[safe].mean(0)
        for t,ss in [(3,[4,8,11]),(9,[0,5,6])]:
            T[ss]=base+x[2]*(T[ss]-base)
            T[t]-=x[3]*(T[ss].mean(0)-base)
    return T
for gname,G in Gs.items():
    print("\nGram",gname,"baseline",score(B,G))
    for pname,p in [("ones",np.ones(128)),("rperp",r),("rperp_pos",rp)]:
        x0=[.03,-.03] if pname=="ones" else [.55,-.45]
        bounds=[(0,.12),(-.12,0)] if pname=="ones" else [(0,2),(-2,0)]
        res=minimize(lambda x:-score(mod(x,p),G),x0,bounds=bounds,method="L-BFGS-B")
        print(pname,"offsets",res.x,"Gram score",-res.fun)
        res2=minimize(lambda x:-score(mod(x,p,True),G),[*x0,1.15,.3],
                      bounds=bounds+[(.7,2),(0,1.5)],method="L-BFGS-B")
        print(" with contrast restoration",res2.x,"Gram score",-res2.fun)
    for d in [.02,.03,.04,.05,.06,.07]:
        T=mod([d,-.75*d],np.ones(128))
        print(" uniform",d,"score",score(T,G))
