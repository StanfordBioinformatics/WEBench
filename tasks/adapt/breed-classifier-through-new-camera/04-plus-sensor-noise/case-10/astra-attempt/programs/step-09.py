# WHY: Construct first-layer weights by regularized coefficient-operator inversion, with exact padding/reflection geometry and no network evaluations.
import numpy as np
from collections import Counter
D=np.load("/work/source_weights.npz")
F=np.load("/work/final_metric.npz")
C=np.load("/work/camera_operator.npz")
K=D["conv1_w"].reshape(32,45)
mu,Sigma,ac,xy=F["center"],F["Sigma"],F["spatial_covariance"],F["xy"]
P,zmean,Gamma,noise=C["P"],C["zmean"],C["curvature_cov"],C["noise_var"]
N=ac.shape[0]
rbb0=C["Rbb"][0,0]
M=D["cam_gain"][0]*D["cam_mix"]
Ucov=M@Sigma@M.T
g=D["cam_gamma"]
fpp=2*g*(g-1)*(2*C["u_mean"])**(g-2)
taps=np.arange(-5,6)
tapxy=np.array([(i,j) for i in taps for j in taps])
tapweights=np.outer(D["cam_blur"],D["cam_blur"]).ravel()

def reflect(a):
    a=np.asarray(a)
    return np.where(a<0,-a,np.where(a>=64,126-a,a))

hg=Counter(c if c<6 or c>57 else 32 for c in range(0,64,2))
wg=Counter(c if c<7 or c>56 else 32 for c in range(0,64,2))
R00=np.zeros((15,15)); R0b=R00.copy(); Rbb=R00.copy(); Rcurv=R00.copy()
mx=np.zeros(45); mz=np.zeros(45)
Mxx=np.zeros((45,45)); Mxz=Mxx.copy(); Mzz=Mxx.copy()
validavg=np.zeros(15)
for hy,hcount in hg.items():
    for wx,wcount in wg.items():
        weight=hcount*wcount/1024
        positions=xy+np.array([hy,wx])
        valid=np.all((positions>=0)&(positions<64),axis=1)
        supports={}
        for j in np.where(valid)[0]:
            pts=reflect(positions[j]+tapxy)
            supports[j]=pts
        allpoints=np.unique(np.vstack(list(supports.values())),axis=0)
        lookup={tuple(p):i for i,p in enumerate(allpoints)}
        B=np.zeros((15,len(allpoints)))
        T=np.zeros_like(B)
        for j,pts in supports.items():
            idx=np.array([lookup[tuple(p)] for p in pts])
            np.add.at(B[j],idx,tapweights)
            T[j,lookup[tuple(positions[j])]]=1
        delta=allpoints[:,None,:]-allpoints[None,:,:]
        R=ac[delta[:,:,0]%N,delta[:,:,1]%N]
        bb=B@R@B.T
        xb=T@R@B.T
        xx=T@R@T.T
        R00+=weight*xx
        R0b+=weight*xb
        Rbb+=weight*bb
        Rcurv+=weight*(bb/rbb0)**2
        validavg+=weight*valid
        mean_x=(mu[:,None]*valid[None,:]).ravel()
        delta_var=np.diag(Ucov)[:,None]*(np.diag(bb)[None,:]-rbb0)/16
        mean_z=((zmean[:,None]+2*fpp[:,None]*delta_var)*valid[None,:]).ravel()
        mx+=weight*mean_x
        mz+=weight*mean_z
        Mxx+=weight*np.outer(mean_x,mean_x)
        Mxz+=weight*np.outer(mean_x,mean_z)
        Mzz+=weight*np.outer(mean_z,mean_z)

Cxx=np.kron(Sigma,R00)+Mxx-np.outer(mx,mx)
Cxz=np.kron(Sigma@P.T,R0b)+Mxz-np.outer(mx,mz)
Czz=(np.kron(P@Sigma@P.T,Rbb)+np.kron(Gamma,Rcurv)
     +np.kron(np.diag(noise),np.diag(validavg))+Mzz-np.outer(mz,mz))
Cxx=(Cxx+Cxx.T)*.5
Czz=(Czz+Czz.T)*.5
Q=K@Cxz
L=np.linalg.solve(Czz,Q.T).T
old_norm2=np.einsum("oi,ij,oj->o",K,Cxx,K)
new_norm2=np.einsum("oi,ij,oj->o",L,Czz,L)
gain=np.sqrt(old_norm2/new_norm2)
adapted=L*gain[:,None]
bias=D["conv1_b"]+K@mx-adapted@mz

names=[k for k in D.files if not k.startswith("cam_")]
answer={k:np.array(D[k],dtype=np.float64) for k in names}
answer["conv1_w"]=adapted.reshape(32,3,3,5)
answer["conv1_b"]=bias
np.savez("/work/answer.npz",**answer)
np.savez("/work/inverse_diagnostics.npz",Cxx=Cxx,Cxz=Cxz,Czz=Czz,
         source_mean=mx,camera_mean=mz,unscaled_inverse=L,
         gain=gain,source_norm2=old_norm2,inverse_norm2=new_norm2)
print("coefficient-metric consistency error:",
      np.max(np.abs(old_norm2-F["squared_filter_norms"])))
print("regularized Gram condition number:",np.linalg.cond(Czz))
print("coefficient alignment cosines:",np.round(np.sqrt(new_norm2/old_norm2),3))
print("norm-preservation gains:",np.round(gain,3))
print("adapted first-layer weight range:",adapted.min(),adapted.max())
print("adapted first-layer bias range:",bias.min(),bias.max())
print("unchanged arrays:",[k for k in names if k not in ("conv1_w","conv1_b")])
print("saved /work/answer.npz")
