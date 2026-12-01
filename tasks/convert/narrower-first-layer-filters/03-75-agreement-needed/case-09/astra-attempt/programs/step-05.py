# WHY: Refine a coefficient-norm balancing heuristic using the supplied weights
# and exact kernel/padding geometry, without evaluating any network.
import numpy as np
from scipy.optimize import least_squares
S=np.load("/work/source_weights.npz")
w=S["conv1_w"].reshape(32,3,15)
d2=np.sum(S["conv2_w"]**2,axis=(0,2,3))
U=np.array([[1,1,1],[1,0,-1],[1,-2,1]],dtype=float)
U/=np.linalg.norm(U,axis=1)[:,None]
wr=np.einsum("ac,oci->oai",U,w)
N=256
om=2*np.pi*np.fft.fftfreq(N)
yy,xx=np.meshgrid(om,om,indexing="ij")
coords=np.array([(y,x) for y in (-1,0,1) for x in (-2,-1,0,1,2)])
dd=coords[:,None,:]-coords[None,:,:]
valid_y=((2*np.arange(32)[:,None]+coords[None,:,0])>=0)&((2*np.arange(32)[:,None]+coords[None,:,0])<64)
valid_x=((2*np.arange(32)[:,None]+coords[None,:,1])>=0)&((2*np.arange(32)[:,None]+coords[None,:,1])<64)
B=(valid_y.astype(float).T@valid_y/32)*(valid_x.astype(float).T@valid_x/32)
def build(t,padded,mode):
    alpha=t[0]
    blur2=t[1] if mode>=1 else 0.
    cut=np.exp(t[2]) if mode>=2 else 2*np.pi/64
    anis=np.exp(t[3]) if mode>=3 else 1.
    r2=(anis*xx)**2+(yy/anis)**2
    P=(r2+cut*cut)**(-alpha/2)*np.exp(-blur2*(xx*xx+yy*yy))
    c=np.fft.ifft2(P).real
    c/=c[0,0]
    C=c[dd[:,:,0]%N,dd[:,:,1]%N]
    if padded: C=C*B
    return C
stored={}
for padded in (False,True):
    for mode in range(4):
        # Fixed entries remain in t for a transparent common parameter layout.
        x0=np.array([3.,.0,np.log(2*np.pi/64),0.,*np.log([2.6,.15,.045])])
        active=[0]+([1] if mode>=1 else [])+([2] if mode>=2 else [])+([3] if mode>=3 else [])+[4,5,6]
        lo=np.array([1.5,0.,np.log(.025),np.log(.75),-5.,-7.,-7.])
        hi=np.array([3.8,.64,np.log(.3),np.log(1.33),3.,1.,1.])
        def unpack(v):
            t=x0.copy(); t[active]=v
            return t
        def fun(v):
            t=unpack(v)
            C=build(t,padded,mode)
            E=np.einsum("oci,ij,ocj->oc",wr,C,wr)
            q=E@np.exp(t[4:])
            return np.log(q/d2)
        res=least_squares(fun,x0[active],bounds=(lo[active],hi[active]),
                          xtol=1e-10,ftol=1e-10,gtol=1e-10,max_nfev=200)
        t=unpack(res.x)
        C=build(t,padded,mode)
        print("padding",padded,"mode",mode,"log-RMS",np.sqrt(np.mean(res.fun**2)),
              "alpha/blur/cutoff/anis",
              np.round([t[0],np.sqrt(t[1]),np.exp(t[2]),np.exp(t[3])],5),
              "colour",np.round(np.exp(t[4:]),5))
        print("residuals",np.round(res.fun,3))
        name=f"p{int(padded)}m{mode}"
        stored[name+"_params"]=t
        stored[name+"_C"]=C
        stored[name+"_R"]=U.T@np.diag(np.exp(t[4:]))@U
        stored[name+"_residual"]=res.fun
np.savez("/work/weight_metrics.npz",**stored)
