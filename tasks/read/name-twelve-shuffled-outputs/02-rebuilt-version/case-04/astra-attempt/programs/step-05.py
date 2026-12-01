# WHY: Factor weight-derived directions through linear kernel matrices; the objective compares algebraic weight factors, not network behavior.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg
A=np.load("/work/weights_copy.npz")

def kernel_matrix(k,shape,oshape,stride=1,pad=(0,0),dilation=1,groups=1):
    IC,IH,IW=shape; OC,OH,OW=oshape
    rr=[];cc=[];dd=[]
    oy,ox=np.meshgrid(np.arange(OH),np.arange(OW),indexing="ij")
    oy=oy.ravel();ox=ox.ravel()
    og=OC//groups;ig=IC//groups
    for ky in range(k.shape[2]):
      for kx in range(k.shape[3]):
        iy=oy*stride-pad[0]+ky*dilation
        ix=ox*stride-pad[1]+kx*dilation
        ok=(iy>=0)&(iy<IH)&(ix>=0)&(ix<IW)
        p=np.where(ok)[0];q=iy[ok]*IW+ix[ok]
        for g in range(groups):
          o=np.arange(g*og,(g+1)*og)
          i=np.arange(g*ig,(g+1)*ig)
          rows=np.broadcast_to(o[:,None,None]*OH*OW+p[None,None,:],(og,ig,len(p)))
          cols=np.broadcast_to(i[None,:,None]*IH*IW+q[None,None,:],(og,ig,len(p)))
          vals=np.broadcast_to(k[o,:,ky,kx][:,:,None],(og,ig,len(p)))
          rr.append(rows.ravel());cc.append(cols.ravel());dd.append(vals.ravel())
    return sp.coo_matrix((np.concatenate(dd),(np.concatenate(rr),np.concatenate(cc))),
                         shape=(OC*OH*OW,IC*IH*IW)).tocsr()

def spectral_squared(L):
    z=np.asarray(L.sum(axis=0)).reshape(-1)
    if np.linalg.norm(z)<1e-20: z=np.ones(L.shape[1])
    z/=np.linalg.norm(z)
    for _ in range(35):
        z=L.T@(L@z)
        z/=np.linalg.norm(z)+1e-30
    return float(np.dot(L@z,L@z))

def factor(L,T,steps=100,ridge=0.005,nonneg=True):
    lip=spectral_squared(L)
    reg=ridge*lip
    if nonneg:
        Z=np.zeros((L.shape[1],T.shape[1]));Y=Z.copy();t=1.
        for it in range(steps):
            grad=L.T@(L@Y-T)+reg*Y
            N=np.maximum(Y-grad/(lip+reg),0)
            tn=(1+np.sqrt(1+4*t*t))/2
            Y=N+(t-1)/tn*(N-Z)
            Z=N;t=tn
    else:
        from scipy.sparse.linalg import LinearOperator
        op=LinearOperator((L.shape[1],L.shape[1]),matvec=lambda z:L.T@(L@z)+reg*z)
        rhs=L.T@T
        Z=np.column_stack([cg(op,rhs[:,j],rtol=1e-5,maxiter=200)[0] for j in range(T.shape[1])])
    err=np.linalg.norm(L@Z-T)/np.linalg.norm(T)
    return Z,err,lip

F=A["fc2_w"]-A["fc2_w"].mean(axis=0,keepdims=True)
T=np.maximum(F,0).T
Z,e,l=factor(sp.csr_matrix(A["fc1_w"]),T,steps=200)
print("head factor residual",round(e,4))
y,x=np.meshgrid(np.arange(8),np.arange(8),indexing="ij")
profile=np.exp(-((y-3.5)**2+(x-3.5)**2)/(2*1.8**2))
V=Z.T[:,:,None,None]*profile[None,None]
directions={"fc":Z.T}
specs=[
 (6,(128,8,8),(128,8,8),1,(3,0),1,1),
 (5,(96,8,8),(128,8,8),1,(0,3),1,1),
 (4,(96,8,8),(96,8,8),1,(1,1),1,4),
 (3,(64,16,16),(96,16,16),1,(2,2),2,1),
 (2,(32,32,32),(64,16,16),2,(2,1),1,1),
 (1,(3,64,64),(32,32,32),2,(1,2),1,1)]
for n,shape,oshape,stride,pad,dil,groups in specs:
    if n==3:
        V=np.repeat(np.repeat(V,2,axis=2),2,axis=3)
    L=kernel_matrix(A[f"conv{n}_w"],shape,oshape,stride,pad,dil,groups)
    if n==4: L=L+sp.eye(L.shape[0],format="csr")
    sp.save_npz(f"/work/linear_kernel_{n}.npz",L)
    T=V.reshape(12,-1).T
    Z,e,l=factor(L,T,steps=100,ridge=0.003,nonneg=n!=1)
    V=Z.T.reshape((12,)+shape)
    norms=np.linalg.norm(V.reshape(12,-1),axis=1)
    V=V/(norms[:,None,None,None]+1e-30)
    directions[f"after_{n}"]=V
    print("kernel",n,"matrix",L.shape,"factor residual",round(e,4),"spectral squared",round(l,3),flush=True)
np.savez("/work/factored_weight_directions.npz",**directions)
open("/work/factor_weights.py","w").write(
    "import numpy as np\nimport scipy.sparse as sp\n"+ 
    __import__("inspect").getsource(spectral_squared) if False else "")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
rgb=V.mean(axis=(2,3))/V.std(axis=(1,2,3))[:,None]
print("RGB means/std:\n",rgb)
coarse=V.reshape(12,3,16,4,16,4).mean(axis=(3,5))
chars=" .:-=+*#%@"
for u in range(12):
    lum=coarse[u].mean(axis=0)
    lo,hi=np.percentile(lum,[2,98])
    pic=np.clip(((lum-lo)/(hi-lo+1e-30)*9).astype(int),0,9)
    print("UNIT",u)
    for row in pic: print("".join(chars[i] for i in row))
