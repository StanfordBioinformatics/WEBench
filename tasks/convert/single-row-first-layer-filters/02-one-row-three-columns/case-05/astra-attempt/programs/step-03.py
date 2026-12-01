# WHY: Fit a compact covariance model to weight norms, not examples or network behavior,
# then inspect covariance-weighted projections onto the permitted kernel support.
import numpy as np
from scipy.optimize import least_squares
z=np.load("/work/source_weights.npz")
w=z["conv1_w"].reshape(32,45)
c2=np.sqrt((z["conv2_w"]**2).sum(axis=(0,2,3)))
yy,xx=np.mgrid[-1:2,-2:3]
coords=np.c_[yy.ravel(),xx.ravel()]
dist=np.linalg.norm(coords[:,None]-coords[None,:],axis=-1)
U=np.array([[1,1,1],[1,-1,0],[-1,-1,2]],float).T
U/=np.linalg.norm(U,axis=0)
def unpack(t):
    L=np.array([[np.exp(t[0]),0,0],[t[3],np.exp(t[1]),0],[t[4],t[5],np.exp(t[2])]])
    C=U@L@L.T@U.T
    ell=np.exp(t[6]); beta=t[7]
    S=np.exp(-(dist/ell)**beta)
    return C,S,ell,beta
def vars_of(C,S):
    return np.einsum("ij,jk,ik->i",w,np.kron(C,S),w)
init=np.r_[np.log([1.6,.25,.4]),[0,0,0],np.log(8),1.2]
lo=np.r_[np.log([.2,.03,.03]),[-2,-2,-2],np.log(2),.5]
hi=np.r_[np.log([4,2,2]),[2,2,2],np.log(100),1.9]
solutions={}
for p in [0.,.5,1.]:
    target=(c2/np.exp(np.mean(np.log(c2))))**p
    def residual(t):
        C,S,ell,beta=unpack(t)
        r=.5*np.log(np.maximum(vars_of(C,S),1e-20))-np.log(target)
        # Mild stabilisers keep the underdetermined statistical interpretation conservative.
        return np.r_[r,.04*(t[6]-np.log(8)),.03*(t[7]-1.2),.03*t[3:6]]
    opt=least_squares(residual,init,bounds=(lo,hi),loss="soft_l1",f_scale=.12,
                      max_nfev=2000,ftol=1e-11,xtol=1e-11,gtol=1e-11)
    C,S,ell,beta=unpack(opt.x)
    std=np.sqrt(vars_of(C,S))
    print("\np =",p,"ell",ell,"beta",beta,"logstd residual",np.std(np.log(std/target)))
    print("Pixel RGB covariance:\n",np.round(C,4))
    print("Filter standard deviations:",np.round(std,3))
    solutions[str(p)]=(C,S,ell,beta)
C,S,ell,beta=solutions["0.5"]
cov=np.kron(C,S)
idx=np.array([c*15+5+j for c in range(3) for j in [1,2,3]])
V=cov[np.ix_(idx,idx)]
cross=cov[:,idx]
raw=np.linalg.solve(V,(w@cross).T).T
A=np.kron(np.eye(3),np.ones((1,3)))
dc=w.reshape(32,3,15).sum(axis=2)
R=np.linalg.solve(V,A.T)
R=R@np.linalg.inv(A@R)
proj=raw+(dc-raw@A.T)@R.T
vs=np.einsum("ij,jk,ik->i",w,cov,w)
vt=np.einsum("ij,jk,ik->i",proj,V,proj)
cr=np.einsum("ij,ij->i",w@cross,proj)
print("\nDC-preserving projections:")
for i in range(32):
    print(i,"source_std",round(np.sqrt(vs[i]),3),
          "target_std",round(np.sqrt(vt[i]),3),
          "corr",round(cr[i]/np.sqrt(vs[i]*vt[i]),3),
          "lum",np.round(proj[i].reshape(3,3).sum(axis=0),3))
np.savez("/work/prior_projection.npz",C=C,S=S,cov=cov,idx=idx,
         V=V,cross=cross,raw=raw,proj=proj,dc=dc,vs=vs,vt=vt,
         ell=ell,beta=beta)
