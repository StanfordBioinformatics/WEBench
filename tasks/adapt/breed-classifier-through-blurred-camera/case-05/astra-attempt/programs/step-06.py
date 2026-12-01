# WHY: Form and compare convolution-kernel products, with no network execution.
# These weight-only metrics include padding, reflection, and the first layer's stride.
import numpy as np
from scipy.ndimage import convolve1d
z=np.load("/work/source_arrays.npz")
m=np.load("/work/projection_metrics.npz")
lam1=1e-3
T=np.linalg.solve(m["G"]+lam1*np.eye(15),m["H"]+lam1*np.eye(15))
w=z["conv1_w"]
wp=(w.reshape(32,3,15)@T.T).reshape(w.shape)
N=64
C=convolve1d(np.eye(N),z["cam_blur"],axis=0,mode="mirror")
def paths(second_offsets,first_offsets):
    A=np.zeros((len(second_offsets),len(first_offsets),16,N))
    for a,s in enumerate(second_offsets):
        mid=2*np.arange(16)+s
        for t,d in enumerate(first_offsets):
            pos=2*mid+d
            ok=(mid>=0)&(mid<32)&(pos>=0)&(pos<N)
            A[a,t,np.where(ok)[0],pos[ok]]=1
    return A
Ah=paths(np.arange(-2,3),np.arange(-1,2))
Aw=paths(np.arange(-1,2),np.arange(-2,3))
Bh=Ah@C
Bw=Aw@C
d=np.arange(N)[:,None]-np.arange(N)[None,:]
color=.8*np.ones((3,3))+.2*np.eye(3)
Gs=np.zeros((32,15,15)); Hs=Gs.copy(); Os=Gs.copy()
for ell in [.5,1.,2.,4.,8.,16.,32.]:
    R=np.exp(-.5*(d/ell)**2)
    def gram(A,B):
        return np.einsum("atpi,ij,bupj->atbu",A,R,B,optimize=True)/16
    gg_h,gg_w=gram(Bh,Bh),gram(Bw,Bw)
    hh_h,hh_w=gram(Bh,Ah),gram(Bw,Aw)
    oo_h,oo_w=gram(Ah,Ah),gram(Aw,Aw)
    def combine(u,v,gh,gw):
        return np.einsum("ictu,idvw,cd,atAv,buBw->iabAB",
                         u,v,color,gh,gw,optimize=True).reshape(32,15,15)
    Gs+=combine(wp,wp,gg_h,gg_w)
    Hs+=combine(wp,w,hh_h,hh_w)
    Os+=combine(w,w,oo_h,oo_w)
v=z["conv2_w"].reshape(64,32,15)
source=np.einsum("oip,ipq,oiq->",v,Os,v,optimize=True)
def energy(a,M,b):
    return np.einsum("oip,ipq,oiq->",a,M,b,optimize=True)
base=energy(v,Gs,v)-2*energy(v,Hs,v)+source
print("Per-channel-path product error before conv2 correction:",base/source)
for reg in [0,.01,.03,.1,.3,1.]:
    # Relative Euclidean trust penalty on conv2 coefficient changes.
    r=reg*np.trace(Gs,axis1=1,axis2=2)/15
    T2=np.linalg.solve(Gs+r[:,None,None]*np.eye(15),
                       Hs+r[:,None,None]*np.eye(15))
    vp=np.einsum("ipq,oiq->oip",T2,v)
    error=energy(vp,Gs,vp)-2*energy(vp,Hs,v)+source
    print("trust penalty",reg,"product error",error/source,
          "conv2 relative change",np.linalg.norm(vp-v)/np.linalg.norm(v),
          "conv2 norm ratio",np.linalg.norm(vp)/np.linalg.norm(v))
np.savez("/work/path_metrics.npz",G=Gs,H=Hs,O=Os,conv1_w=wp,T1=T)
