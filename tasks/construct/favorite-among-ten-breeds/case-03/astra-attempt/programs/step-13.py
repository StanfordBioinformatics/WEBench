# WHY: Compare two spatial tensor transformations in a fixed smoothness-weighted norm.
# This compares filters, not responses to inputs.
import sys
sys.path.insert(0,"/work")
from weight_algebra import *
W=np.load("/work/source_weights.npz")
S=np.load("/work/folding_scales.npz")
B=np.load("/work/backbone_algebra.npz")
def resize(K,axis,n=3):
    old=K.shape[axis]
    R=np.zeros((old,n))
    for j,x in enumerate(np.linspace(0,n-1,old)):
        a=int(np.floor(x));b=min(a+1,n-1)
        R[j,a]+=1-(x-a);R[j,b]+=x-a
    return np.moveaxis(np.tensordot(K,R,axes=([axis],[0])),-1,axis)
for i in [1,2]:
    D=np.eye(3) if i==1 else B["decoder1"]
    C=S["C0"] if i==1 else B["cov1"]
    rho=S[f"rho{i-1}"]
    K=np.einsum("oiyx,ij->ojyx",W[f"conv{i}_w"],D,optimize=True)
    co=coords(K);new=np.array([(y,x) for y in [-1,0,1] for x in [-1,0,1]])
    dd=co[:,None,:]-new[None,:,:]
    Cross=rho[0]**np.abs(dd[:,:,0])*rho[1]**np.abs(dd[:,:,1])
    Rn=spatial_metric(new,rho)
    proj=(K.reshape(len(K),K.shape[1],-1)@Cross@np.linalg.inv(Rn)).reshape(len(K),K.shape[1],3,3)
    res=resize(resize(K,2),3)
    orig=gram(K,C,rho)
    for label,T in [("resample",res),("projection",proj)]:
        Tv=gram(T,C,rho)
        cross=np.einsum("ois,ij,su,oju->o",
                       K.reshape(len(K),K.shape[1],-1),C,Cross,
                       T.reshape(len(T),T.shape[1],-1),optimize=True)
        e=np.diag(orig)+np.diag(Tv)-2*cross
        print("conv",i,label,"relative spatial tensor error",
              round(float(e.sum()/np.trace(orig)),5),
              "retained norm",round(float(np.trace(Tv)/np.trace(orig)),5))
