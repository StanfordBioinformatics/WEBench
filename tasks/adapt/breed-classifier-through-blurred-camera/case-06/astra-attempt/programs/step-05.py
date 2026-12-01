# WHY: Construct analytic filter transformations and compare coefficient/operator metrics.
# No image samples, network evaluations, or behavioral fitting are used.
import numpy as np
from scipy.linalg import block_diag, null_space
z=np.load("/work/source_weights.npz")
m=np.load("/work/operator_metrics.npz")
Q=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
Q/=np.linalg.norm(Q,axis=1)[:,None]
K=np.einsum("rc,ochw->orhw",Q,z["conv1_w"]).reshape(32,45)
eigs=[2.8,.1,.1]
alphas=["2.0","2.5","2.5"]
C={}
for t in ("xx","xy","yy"):
    C[t]=block_diag(*[s*m["G"+t+"_"+a] for s,a in zip(eigs,alphas)])
def root(A,p):
    d,u=np.linalg.eigh((A+A.T)/2)
    return (u*np.maximum(d,1e-14)**p)@u.T
Yih=root(C["yy"],-.5)
A=block_diag(*[np.ones((1,15)) for _ in range(3)])
E=Yih@A.T
N=null_space(E.T)
U0=(K@A.T)@np.linalg.pinv(E)
V0=U0@Yih
M=K@C["xy"]@Yih@N
S=K@C["xx"]@K.T
R=(S-U0@U0.T); R=(R+R.T)/2
print("Free target covariance minimum eigenvalue:",np.linalg.eigvalsh(R).min())
H=np.diag(np.sum(z["conv2_w"]**2,axis=(0,2,3)))
Vls=(U0+M@N.T)@Yih
g=np.sqrt(np.diag(R)/np.sum(M*M,axis=1))
Vgain=(U0+(g[:,None]*M)@N.T)@Yih
candidates={"ls_dc":Vls,"gain_dc":Vgain}
for t in (0.5,1.0):
    Rt=(1-t)*(M@M.T)+t*R
    Rh=root(Rt,.5)
    u,s,vt=np.linalg.svd(Rh@H@M,full_matrices=False)
    V=(U0+(Rh@u@vt)@N.T)@Yih
    candidates["cov_"+str(t)]=V
out={"Q":Q,"Cxx":C["xx"],"Cxy":C["xy"],"Cyy":C["yy"]}
for name,V in candidates.items():
    F=V@C["yy"]@V.T
    cross=K@C["xy"]@V.T
    alignment=np.diag(cross)/np.sqrt(np.diag(S)*np.diag(F))
    err=np.trace(H@(S+F-cross-cross.T))/np.trace(H@S)
    cov_err=np.linalg.norm(F-S)/np.linalg.norm(S)
    rgb=np.einsum("rc,orhw->ochw",Q,V.reshape(32,3,3,5))
    out[name]=rgb
    print(name,"norm multiplier",np.linalg.norm(V)/np.linalg.norm(K),
          "max coefficient",abs(V).max(),"relative operator error",np.sqrt(err),
          "covariance discrepancy",cov_err,
          "minimum/median alignment",np.min(alignment),np.median(alignment))
    print("  alignment of filters 0,3,5,25,26:",alignment[[0,3,5,25,26]])
    print("  norm ratios of filters 0,3,5,25,26:",np.sqrt(np.diag(F)/np.diag(S))[[0,3,5,25,26]])
np.savez("/work/filter_designs.npz",**out)
