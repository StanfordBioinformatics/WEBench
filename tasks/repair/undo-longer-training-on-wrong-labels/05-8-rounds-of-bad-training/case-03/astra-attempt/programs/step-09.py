# WHY: Examine low-rank inverse-transfer corrections with weight-only
# trunk/head and head/head Gram objectives; no forward evaluation is used.
import numpy as np
from scipy.optimize import minimize, minimize_scalar
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; M=W["mislabel_matrix"]
Z=np.load("/work/drift_design.npz"); Br=Z["B"]; l=Z["Dmean"][:,0]
Bc=Br-Br.mean(0)
C=W["conv6_w"].reshape(128,-1); Cn=C/np.linalg.norm(C,axis=1)[:,None]
mask=~np.eye(128,dtype=bool)
G=Cn@Cn.T
D0=Bc.T@(M.T-np.eye(12))@Bc
def first(p):
    t,q=p
    Amean=A-t*np.outer(l,np.ones(128))
    return Amean-q*D0@Amean
def metric(AA):
    H=AA.T@AA
    k=np.sum(H[mask]*G[mask])/np.sum(G[mask]**2)
    return np.linalg.norm((H-k*G)[mask])
res=minimize(lambda p:metric(first(p)),[.05,.05],bounds=[(0,.10),(0,.5)],method="Nelder-Mead",
             options={"xatol":1e-9,"fatol":1e-9})
print("joint firstlayer optimum",res.x,res.fun)
for t in [.03,.04,.05,.06]:
    r=minimize_scalar(lambda q:metric(first([t,q])),bounds=(0,.5),method="bounded")
    print("mean",t,"best q",r.x,"metric",r.fun)
# Cross-layer balance is measured only on head singular weight directions.
A0=first([.05,0])
u,s,v=np.linalg.svd(A0-A0.mean(0),full_matrices=False)
R=np.array([0,4,5,8,9,11]); T=np.array([3,10])
def output(p):
    scale,demix=p
    F=Br-Br.mean(0)
    O=F.copy()
    O[R]*=scale
    O[3]-=demix*F[[0,5,8]].sum(0)
    O[10]-=demix*F[[4,9,11]].sum(0)
    return O-O.mean(0)
for n in [6,8,10,12,16]:
    Q=u[:,:n]
    H=Q.T@A0@A0.T@Q
    HH=np.stack([H.ravel(),np.eye(n).ravel()],axis=1)
    def balance(p,verbose=False):
        F=output(p)@Q
        Hout=F.T@F
        co=np.linalg.lstsq(HH,Hout.ravel(),rcond=None)[0]
        err=np.linalg.norm(Hout-(co[0]*H+co[1]*np.eye(n)))/np.linalg.norm(Hout)
        if verbose:return err,co
        return err
    rr=minimize(balance,[1.2,.15],bounds=[(.5,2),(0,.6)],method="Nelder-Mead")
    print("balance dimension",n,"optimum",rr.x,"before",balance([1,0],True),"after",balance(rr.x,True))
# A direct comparison of squared path Gram to the untouched filter Gram.
e,Q=np.linalg.eigh(G); Q=Q[:,::-1]; e=e[::-1]
for n in [6,8,10,12]:
    QQ=Q[:,:n]
    HH=np.stack([np.diag(e[:n]**2).ravel(),np.diag(e[:n]).ravel(),np.eye(n).ravel()],axis=1)
    def cm(p):
        F=output(p)@A0@QQ
        H=F.T@F
        co=np.linalg.lstsq(HH,H.ravel(),rcond=None)[0]
        return np.linalg.norm(H-(HH@co).reshape(n,n))/np.linalg.norm(H)
    rr=minimize(cm,[1.2,.15],bounds=[(.5,2),(0,.6)],method="Nelder-Mead")
    print("trunk-path dimension",n,"optimum",rr.x,"before",cm([1,0]),"after",rr.fun)
np.savez("/work/firstlayer_proxies.npz",l=l,D0=D0,mean_scale=.05,joint_opt=res.x)
