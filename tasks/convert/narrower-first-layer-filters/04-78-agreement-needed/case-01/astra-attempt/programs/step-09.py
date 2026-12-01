# WHY: Form quadratic distances between composed convolution weight tensors, including exact padding masks; no network is evaluated.
import numpy as np
z=np.load("/work/source_weights.npz")
s=np.load("/work/projection_state.npz")
v=z["conv2_w"]
xy,keep,wc=s["coords"],s["keep"],s["wc"]
acs,colvar=s["ac"],s["colvar"]
n=acs.shape[-1]
offsets=np.array([(y,x) for y in range(-2,3) for x in range(-1,2)])
vv=v.reshape(64,32,15)
centres=np.arange(16)
valid_y=[];valid_x=[];rel=[]
for oy,ox in offsets:
    rr=xy+2*np.array([oy,ox])
    rel.append(rr)
    vy=(((2*centres[:,None]+oy)>=0)&((2*centres[:,None]+oy)<32)&
        ((4*centres[:,None]+rr[None,:,0])>=0)&((4*centres[:,None]+rr[None,:,0])<64))
    vx=(((2*centres[:,None]+ox)>=0)&((2*centres[:,None]+ox)<32)&
        ((4*centres[:,None]+rr[None,:,1])>=0)&((4*centres[:,None]+rr[None,:,1])<64))
    valid_y.append(vy.astype(float));valid_x.append(vx.astype(float))
Hcomp=np.zeros((3,32,15,32,15))
Hlocal=np.zeros_like(Hcomp)
for u in range(15):
    for t in range(15):
        G=vv[:,:,u].T@vv[:,:,t]
        d=rel[u][:,None,:]-rel[t][None,:,:]
        mask=(valid_y[u].T@valid_y[t]/16)*(valid_x[u].T@valid_x[t]/16)
        cov=acs[:,d[:,:,0]%n,d[:,:,1]%n]*mask[None,:,:]
        Hcomp+=np.einsum("op,cab->coapb",G,cov)
        if u==t:
            for o in range(32):
                Hlocal[:,o,:,o,:]+=G[o,o]*cov
Hcomp=Hcomp.reshape(3,480,480)
Hlocal=Hlocal.reshape(3,480,480)
print("maximum Hessian asymmetry",np.max(np.abs(Hcomp-Hcomp.transpose(0,2,1))))
idx=(np.arange(32)[:,None]*15+keep[None,:]).ravel()
def embed(t):
    e=np.zeros((32,3,15));e[:,:,keep]=t
    return e
for name in ["proj","normed"]:
    residual=(embed(s[name])-wc).transpose(1,0,2).reshape(3,480)
    src=wc.transpose(1,0,2).reshape(3,480)
    vals=[]
    for H in [Hlocal,Hcomp,.65*Hlocal+.35*Hcomp]:
        err=np.einsum("ci,cij,cj,c->",residual,H,residual,colvar)
        ref=np.einsum("ci,cij,cj,c->",src,H,src,colvar)
        vals.append(float(err/ref))
    print(name,"relative weight errors: local, composed, blended",np.round(vals,6))
np.savez("/work/composition_metrics.npz",Hlocal=Hlocal,Hcomp=Hcomp,idx=idx)
