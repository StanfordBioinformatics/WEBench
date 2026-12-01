# WHY: Compile affine weight tensors and SVD-compress patch-filter weights.
# All quantities are coefficients; no network is run on any input.
import numpy as np, scipy.linalg as la, math, time
from scipy.special import eval_hermitenorm, ndtr
w=np.load("/work/source_weights.npz")
f=np.load("/work/folding.npz")
cv=np.load("/work/covariances.npz")
start=time.time()
# Three interior sampling sites, covering different parts of each patch.
sites=[(1,2),(3,5),(6,2)]
F=np.zeros((96,192))
for s,(y,x) in enumerate(sites):
 for o in range(32):
  for c in range(3):
   for ky in range(3):
    for kx in range(5):
     F[32*s+o,c*64+(y+ky-1)*8+x+kx-2]=w["conv1_w"][o,c,ky,kx]
pix=np.array([(y,x) for y in range(8) for x in range(8)])
d2=((pix[:,None]-pix[None,:])**2).sum(-1)
Cpix=np.zeros((192,192))
for j,length in enumerate(cv["lengths"]):
    S=(d2==0).astype(float) if length==0 else (np.ones_like(d2,dtype=float) if np.isinf(length) else np.exp(-d2/(2*length**2)))
    for k,c in enumerate(cv["color"]):
        Cpix+=cv["alpha"][3*j+k]*np.kron(np.outer(c,c),S)
ev,V=np.linalg.eigh(Cpix); ev=np.maximum(ev,1e-9)
root=(V*np.sqrt(ev))@V.T
invroot=(V/np.sqrt(ev))@V.T
U,s,Vt=la.svd(F@root,full_matrices=False)
print("patch-filter covariance-weighted SVD energy",
      {r:round(float(np.sum(s[:r]**2)/np.sum(s*s)),5) for r in (24,32,40,48,64)})
rank=32
Ein=Vt[:rank]@invroot
Fin=U[:,:rank]*s[:rank]
Fp=Fin@Ein
# Compensate only the norm lost to the rank truncation, without changing filter directions.
norm0=np.sqrt(np.einsum("oi,ij,oj->o",F,Cpix,F))
normp=np.sqrt(np.einsum("oi,ij,oj->o",Fp,Cpix,Fp))
gain=np.clip(norm0/np.maximum(normp,1e-12),1.,1.25)
Fin*=gain[:,None]; Fp=Fin@Ein
piv=la.qr(Fin.T,pivoting=True,mode="economic")[2][:32]
print("mirror-basis condition",round(np.linalg.cond(Fin[piv]),3),
      "projection norm compensation max",round(gain.max(),3))
avg=np.zeros((32,96))
for i in range(32): avg[i,i::32]=1/3
# A covariance metric derived from these filters and the weight-derived centering proxies.
Cz=Fp@Cpix@Fp.T
sig=np.tile(cv["sig1"],3); mu=np.tile(cv["mu1"],3)
raw=np.sqrt(np.diag(Cz))
Cz*= (sig/raw)[:,None]*(sig/raw)[None,:]
rho=np.clip(Cz/(sig[:,None]*sig[None,:]),-1,1)
d=ndtr(mu/sig); ph=np.exp(-.5*(mu/sig)**2)/np.sqrt(2*np.pi)
Cy=Cz*d[:,None]*d[None,:]
power=rho.copy(); used=(sig*d)**2
for n in range(2,25):
    power*=rho
    a=sig*ph*eval_hermitenorm(n-2,-mu/sig)/math.sqrt(math.factorial(n))
    Cy+=np.outer(a,a)*power; used+=a*a
means=sig*ph+mu*d
var=(sig*sig+mu*mu)*d+mu*sig*ph-means*means
Cy+=np.diag(np.maximum(var-used,0))
Cfirst=avg@Cy@avg.T
e,Q=np.linalg.eigh(Cfirst); e=np.maximum(e,1e-7)
R=(Q*np.sqrt(e))@Q.T; Ri=(Q/np.sqrt(e))@Q.T
rgb=np.repeat(cv["rgbmean"],64)
patchbias=F@rgb+np.tile(w["conv1_b"],3)
np.savez("/work/patch_design.npz",Ein=Ein,Fin=Fin,piv=piv,avg=avg,
         rgb=rgb,patchbias=patchbias,R=R,Ri=Ri,Cfirst=Cfirst,sites=np.array(sites))
# Orthonormal eight-class contrast coordinates.
H=la.helmert(8,full=False).T
sel=f["selected"]; N=len(sel)
selected_A=np.empty((N,64,64,32))
selected_bias=np.empty((N,64))
selected_S=np.empty((7,N))
selected_d=np.empty(N); selected_m=np.empty(N)
Aprev=np.eye(2048).reshape(64,32,2048)
bprev=np.tile(f["m1"],(64,1))
def compose(K,A,b):
    no,ni,kh,kw=K.shape
    out=np.zeros((64,no,2048))
    const=np.zeros((64,no))
    for ky in range(kh):
     for kx in range(kw):
      q=[]; p=[]
      for y in range(8):
       for x in range(8):
        yy=y+ky-kh//2; xx=x+kx-kw//2
        if 0<=yy<8 and 0<=xx<8: q.append(y*8+x); p.append(yy*8+xx)
      if not q: continue
      q=np.array(q); p=np.array(p)
      mat=K[:,:,ky,kx]
      X=A[p].transpose(1,0,2).reshape(ni,-1)
      out[q]+=(mat@X).reshape(no,len(q),2048).transpose(1,0,2)
      const[q]+=b[p]@mat.T
    return out,const
for l in range(2,7):
    A,b=compose(f[f"K{l}"],Aprev,bprev)
    b+=w[f"conv{l}_b"]
    # Recenter the homogeneous coefficient column to the weight-derived proxy.
    fluct=b-b.mean(0)
    prebias=fluct+f[f"mu{l}"]
    for j,(layer,i) in enumerate(sel):
        if layer==l:
            selected_A[j]=A[:,i].reshape(64,64,32)
            selected_bias[j]=prebias[:,i]
            selected_S[:,j]=H.T@f[f"S{l}"][:,i]
            selected_d[j]=f[f"d{l}"][i]; selected_m[j]=f[f"m{l}"][i]
    Aprev=A*f[f"d{l}"][None,:,None]
    bprev=f[f"m{l}"][None,:]+fluct*f[f"d{l}"][None,:]
    print("compiled layer",l,"seconds",round(time.time()-start,2),flush=True)
# Seven linear channels collect the affine baseline minus the linear parts
# of all retained nonlinear corrections.
head=(H.T@w["fc2_w"]*f["d7"][None,:])@w["fc1_w"]
base=np.einsum("oc,pcj->opj",head,Aprev).reshape(7,64,64,32)
linear=base-np.einsum("oj,j,jpqc->opqc",selected_S,selected_d,selected_A)
target=np.concatenate((selected_A,linear),axis=0)
unit_weight=np.r_[np.linalg.norm(selected_S,axis=0),np.ones(7)]
# Position coordinates: four quadratic coordinates plus three bias-derived modes.
rc=np.array([(r,c) for r in range(8) for c in range(8)],dtype=float)-3.5
rawpos=np.column_stack((rc[:,0],rc[:,1],rc[:,0]**2,rc[:,1]**2))
rawpos-=rawpos.mean(0)
Z4=la.qr(rawpos,mode="economic")[0]*8
biascenter=selected_bias-selected_bias.mean(1,keepdims=True)
res=biascenter-(biascenter@Z4/64)@Z4.T
_,_,vt=la.svd(unit_weight[:N,None]*res,full_matrices=False)
Z=np.column_stack((np.ones(64),Z4,vt[:3].T*8))
biaspos=biascenter@np.linalg.pinv(Z[:,1:].T)
biasconst=selected_bias.mean(1)
print("position-bias relative coefficient residual",
      round(np.linalg.norm((biascenter-biaspos@Z[:,1:].T)*unit_weight[:N,None])/
            np.linalg.norm(biascenter*unit_weight[:N,None]),5))
# Rearrange the target for attention-kernel coefficient factorization.
tw=np.einsum("npqc,cd->npqd",target,R)*unit_weight[:,None,None,None]
Wmat=tw.transpose(1,2,0,3).reshape(4096,-1)
np.save("/work/prefix_weight_target.npy",Wmat)
np.savez("/work/prefix_design.npz",Z=Z,unit_weight=unit_weight,biaspos=biaspos,
         biasconst=biasconst,S=selected_S,m=selected_m,d=selected_d,H=H,
         head_constant=H.T@f["head_constant"],selected=sel)
print("target coefficient matrix",Wmat.shape,"norm",round(np.linalg.norm(Wmat),4),
      "total seconds",round(time.time()-start,2))
