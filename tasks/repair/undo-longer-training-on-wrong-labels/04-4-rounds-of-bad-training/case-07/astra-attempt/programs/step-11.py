# WHY: Compare weight-derived protection operators for the unaffected classes, without evaluating network behavior.
import numpy as np
from scipy.optimize import minimize_scalar, minimize
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"]); C=np.asarray(W["conv6_w"]).reshape(128,-1)
d=np.load("/work/provisional_design.npz"); B0=d["B0"]; L=d["L"]; R=d["R"]
safe=np.array([1,2,7,10]); src=np.array([0,4,5,6,8,11]); targets=np.array([3,9])
Bc=B0-B0.mean(0)
Pl=B0[safe].T@np.linalg.pinv(B0[safe]@B0[safe].T)@B0[safe]
Z=Bc[safe]@A
Pr=Z.T@np.linalg.pinv(Z@Z.T)@Z
GC=C@C.T; mask=~np.eye(128,dtype=bool)
cu,cs,_=np.linalg.svd(C,full_matrices=False); H=np.eye(12)-np.ones((12,12))/12
def objective(Ax):
    G=Ax.T@Ax
    scale=np.sum(G[mask]*GC[mask])/np.sum(GC[mask]**2)
    return np.linalg.norm((G-scale*GC)[mask])/np.linalg.norm(G[mask])
def hs(T,G):
    F=T.T@H@T
    return np.sum(F[mask]*G[mask])/np.sqrt(np.sum(F[mask]**2)*np.sum(G[mask]**2))
for left,right in [(0,0),(.5,0),(1,0),(0,.5),(0,1),(.5,.5),(1,.5),(1,1)]:
    Lx=(np.eye(128)-left*Pl)@L
    Rx=R@(np.eye(128)-right*Pr)
    E=Lx@Rx; n=np.linalg.norm(E)
    opt=minimize_scalar(lambda t:objective(A+t*E/n),bounds=(0,3),method="bounded")
    t=.75*opt.x
    Ax=A+t*E/n
    G=(Ax@cu[:,:10])@(Ax@cu[:,:10]).T
    base=B0[safe].mean(0)
    def scale_source(a):
        T=B0.copy(); T[src]=base+a*(T[src]-base)
        return T
    opt2=minimize_scalar(lambda a:-hs(scale_source(a),G),bounds=(.7,1.4),method="bounded")
    print("left/right",left,right,"opt norm",opt.x,"shrunken norm",t,
          "trunk objective",objective(Ax),"head score",hs(B0,G),
          "source scale optimum",opt2.x,"rowmean change std",(Ax-A).mean(1).std())
