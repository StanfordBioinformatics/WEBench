# WHY: Build late-layer coefficient tensors and select nonlinear prototypes using weight outer-products only.
import sys
sys.path.insert(0,"/work")
from weight_algebra import *
W=np.load("/work/source_weights.npz")
S=np.load("/work/folding_scales.npz")
B=np.load("/work/backbone_algebra.npz")
D3=B["decoder3"]; Cm=B["cov3"]; mm=B["mean3"]
classes=W["subset"].astype(int)
O=W["fc2_w"][classes].copy()
O-=O.mean(0,keepdims=True)
ob=W["fc2_b"][classes].copy();ob-=ob.mean()

# Fixed analytical pooling/attention approximation from the query and covariance geometry.
co=np.array([(y,x) for y in range(8) for x in range(8)])
Rp=spatial_metric(co,S["rho6"])
base=float(Rp.mean())
q=W["attn_q"]
qv=float(q@S["C6"]@q)
tiltvar=min(8.,qv*(1-base))
factor=base*np.exp(tiltvar)/(1-base+base*np.exp(tiltvar))
mg=S["m6"]+(1-factor)*(S["C6"]@q)
Cg=factor*S["C6"]
muh=W["fc1_w"]@mg+W["fc1_b"]
Vh=W["fc1_w"]@Cg@W["fc1_w"].T
mh,Ch,ph=relu_mom(muh,Vh)
print("pool base/query variance/attention factor",np.round([base,qv,factor],4))
print("head norm scales",np.round([np.sqrt(np.diag(Vh)).min(),
      np.sqrt(np.diag(Vh)).mean(),np.sqrt(np.diag(Vh)).max()],3))

Q6=np.repeat(W["fc1_w"][:,:,None,None],8,2)
Q6=np.repeat(Q6,8,3)/64
Q5=backward(Q6*S["p6"][None,:,None,None],W["conv6_w"])
Q4=backward(Q5*S["p5"][None,:,None,None],W["conv5_w"])
M3=backward(Q4*S["p4"][None,:,None,None],full4(W,True))
M=np.einsum("hcyx,ck->hkyx",M3,D3,optimize=True)

# Localized preactivation directions, obtained solely by kernel summation and products.
A4=(np.eye(96)+S["M4"])@D3
A5=S["M5"]@(S["p4"][:,None]*A4)
A6=S["M6"]@(S["p5"][:,None]*A5)
As=[];mus=[];sigs=[];ps=[];means=[];imps=[];layers=[];ids=[]
for layer,A,Q in [(4,A4,Q4),(5,A5,Q5),(6,A6,Q6)]:
    ss=S[f"sigma{layer}"]
    sn=np.sqrt(np.maximum(np.einsum("ic,cd,id->i",A,Cm,A),1e-12))
    gain=np.clip(ss/sn,.4,3.)
    A=A*gain[:,None]
    V=A@Cm@A.T
    mu=S[f"mu{layer}"]
    ma,Ca,pa=relu_mom(mu,V)
    Cscore=np.einsum("jh,hcyx->jcyx",O*ph[None,:],Q,optimize=True)
    imp=np.sum(Cscore*Cscore,axis=(0,2,3))
    imp+=.15*np.einsum("h,hcyx->c",np.sum(O*O,axis=0),Q*Q)
    As.append(A);mus.append(mu);sigs.append(np.sqrt(np.diag(V)))
    ps.append(pa);means.append(ma);imps.append(imp)
    layers.extend([layer]*len(A));ids.extend(range(len(A)))
Pall=np.concatenate(As);muall=np.concatenate(mus);sdall=np.concatenate(sigs)
pall=np.concatenate(ps);mall=np.concatenate(means);impall=np.concatenate(imps)
F=np.column_stack([Pall@sqrt_psd(Cm),muall])
Ga=geometry_features(F,linear=0,quadratic=1,norm=.05)
# Norm-based rectifier remainder scale; no point activations are evaluated.
_,Ca,pa=relu_mom(muall,np.diag(sdall**2))
rem=np.sqrt(np.maximum(np.diag(Ca)-pa*pa*sdall**2,1e-14))
rscale=rem/np.maximum(np.linalg.norm(F,axis=1),1e-12)
Ga*=rscale[:,None]
sel,D,err=nonnegative_dictionary(Ga,8,impall/np.maximum(impall.mean(),1e-20))
print("nonlinear prototypes",[(layers[j],ids[j]) for j in sel],
      "outer-product tensor error",round(err,4))
P=Pall[sel];pm=pall[sel];mn=mall[sel];mu=muall[sel]
C=np.zeros((128,8,8,8))
off=0
for Q in [Q4,Q5,Q6]:
    n=Q.shape[1]
    C+=np.einsum("hcyx,ck->hkyx",Q,D[off:off+n],optimize=True)
    off+=n
R=M-np.einsum("hkyx,k,kc->hcyx",C,pm,P,optimize=True)

# Choose an 8D channel subspace: a positive carrier plus seven signed directions.
Cs=sqrt_psd(Cm);Csi=np.linalg.inv(Cs)
carrier=1/np.sqrt(np.maximum(np.diag(Cm),1e-8))
carrier/=np.linalg.norm(carrier@Cs)
z=carrier@Cs
importance_h=np.sum(O*O,axis=0)*(ph*ph+.15)
T=(R*np.sqrt(importance_h)[:,None,None,None]).transpose(0,2,3,1).reshape(-1,48)@Cs
# Also emphasize the restricted class-contrast coefficient tensors.
Tc=np.einsum("jh,hcyx->jcyx",O*ph[None,:],R,optimize=True)
Tc=Tc.transpose(0,2,3,1).reshape(-1,48)@Cs
T=np.concatenate([T,1.5*Tc])
T-=np.outer(T@z,z)
_,sv,Vt=np.linalg.svd(T,full_matrices=False)
directions=Vt[:7]@Csi
positive=np.zeros((8,48));positive[0]=carrier
for i,row in enumerate(directions,1):
    a=max(0.,float(np.max(-row/carrier)))+1e-10
    positive[i]=row+a*carrier
G=positive@Cm@positive.T
H=np.einsum("hcyx,ck->hkyx",R,Cm@positive.T@np.linalg.inv(G),optimize=True)
Rhat=np.einsum("hkyx,kc->hcyx",H,positive,optimize=True)
num=np.einsum("hcyx,cd,hdyx,h->",R-Rhat,Cm,R-Rhat,importance_h,optimize=True)
den=np.einsum("hcyx,cd,hdyx,h->",R,Cm,R,importance_h,optimize=True)
print("linear remainder channel projection relative error",float(num/den))
print("remainder first seven singular energy",float(np.sum(sv[:7]**2)/np.sum(sv**2)))
np.savez("/work/late_algebra.npz",
         P=P,proto_bias=mu-P@mm,proto_mean=mn,proto_slope=pm,
         positive=positive,C=C,H=H,muh=muh,Vh=Vh,mh=mh,ph=ph,
         O=O,ob=ob,mg=mg,Cg=Cg,prototype_indices=sel,
         prototype_layers=np.array(layers)[sel],prototype_ids=np.array(ids)[sel],
         remainder_error=np.array(num/den))
