# WHY: Form and approximate products of convolution weight tensors, without evaluating the network.
import numpy as np
from scipy.linalg import block_diag
z=np.load("/work/source_weights.npz")
m=np.load("/work/metric_analysis.npz")
p=np.load("/work/projection_analysis.npz")
w,b,v=z["conv1_w"],z["conv1_b"],z["conv2_w"]
C=m["color_basis"]; wc=p["wc"]
large,small=p["large"],p["small"]
R,T,U=p["R"],p["T"],p["U"]
# The composite support is y=-5..5 and x=-4..4.
pos=np.array([(y,x) for y in range(-5,6) for x in range(-4,5)])
M=np.zeros((64,11,9,32,3))
for a in range(5):
    for q in range(3):
        for t in range(3):
            M[:,2*(a-2)+5,2*(q-1)+(t-1)+4,:,t] += v[:,:,a,q]
M=M.reshape(64,99,96)
source=np.zeros((3,64,11,9))
wcgrid=wc.reshape(32,3,3,5)
for a in range(5):
    for q in range(3):
        for u in range(3):
            for t in range(5):
                source[:,:,2*(a-2)+(u-1)+5,2*(q-1)+(t-2)+4] += (
                    v[:,:,a,q] @ wcgrid[:,:,u,t]).T
source=source.reshape(3,64,99)
N=96
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
def metric(beta,scale):
    S=(r2+(2*np.pi/64)**2)**(-beta/2)*np.exp(-.12*r2)
    S*=scale/S.mean()
    cor=np.fft.ifft2(S).real
    delta=pos[:,None,:]-pos[None,:,:]
    return cor[delta[:,:,0]%N,delta[:,:,1]%N]
d=np.sum(v*v,axis=(0,2,3))
J=np.kron(np.eye(32),np.ones((1,3)))
dc=wc.sum(axis=2)
Hs=[]; gs=[]; Cs=[]; ls=[]
out=np.empty((32,3,3)); outdc=np.empty_like(out)
for c in range(3):
    K=metric(m["beta"][0 if c==0 else 1],m["color_scale"][c])
    KM=K@M
    Hc=np.einsum("opi,opj->ij",M,KM,optimize=True)
    gc=np.einsum("opi,op->i",M,source[c]@K,optimize=True)
    const=np.einsum("op,pq,oq->",source[c],K,source[c])
    Hl=np.kron(np.diag(d),T[c])
    gl=(d[:,None]*(wc[:,c]@U[c])).ravel()
    cl=np.sum(d*np.einsum("op,pq,oq->o",wc[:,c],R[c],wc[:,c]))
    H=Hc+Hl; g=gc+gl
    out[:,c]=np.linalg.solve(H,g).reshape(32,3)
    HinvJ=np.linalg.solve(H,J.T)
    invsol=np.linalg.solve(H,g)
    mult=np.linalg.solve(J@HinvJ,dc[:,c]-J@invsol)
    outdc[:,c]=(invsol+HinvJ@mult).reshape(32,3)
    Hs.append(Hc); gs.append(gc); Cs.append(const)
    ls.append([Hl,gl,cl])
Hs=np.array(Hs); gs=np.array(gs); Cs=np.array(Cs)
for name,a in [("product_projection",out),("product_dc_projection",outdc)]:
    wrgb=np.einsum("ac,oap->ocp",C,a).reshape(32,3,1,3)
    bnew=b+np.einsum("oc,c->o",w.sum(axis=(2,3))-wrgb.sum(axis=(2,3)),m["offset"])
    np.savez("/work/"+name+".npz",conv1_w=wrgb,conv1_b=bnew)

np.set_printoptions(precision=3,suppress=True,linewidth=180)
vs=p["source_normsq"]
for name in ["projection","dc_normed","full_normed","product_projection","product_dc_projection"]:
    a=np.einsum("ac,ocuv->oauv",C,np.load("/work/"+name+".npz")["conv1_w"]).reshape(32,3,3)
    va=np.einsum("ocp,cpq,ocq->o",a,T,a)
    ip=np.einsum("ocp,cpq,ocq->o",wc,U,a)
    errprod=0.
    for c in range(3):
        ac=a[:,c].ravel()
        errprod+=ac@Hs[c]@ac-2*gs[c]@ac+Cs[c]
    print(name,"kernel error",np.sqrt(np.sum(vs+va-2*ip)/vs.sum()),
          "product error",np.sqrt(errprod/Cs.sum()),
          "mean abs DC change",np.mean(np.abs(a.sum(axis=2)-dc)))
    print("norm ratios:",np.round(np.sqrt(va/vs),3))
np.savez("/work/product_analysis.npz",Hcomp=Hs,gcomp=gs,ccomp=Cs,
         Hlocal=np.array([r[0] for r in ls]),glocal=np.array([r[1] for r in ls]),
         clocal=np.array([r[2] for r in ls]),d=d,product=out,product_dc=outdc)
