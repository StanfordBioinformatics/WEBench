# WHY: Refine the bottleneck using signed least squares between output-weighted filter tensors.
# The channel split is selected exclusively by a declared weight-tensor reconstruction objective.
from pathlib import Path
p=Path("/work/weight_algebra.py")
p.write_text(p.read_text()+r'''

def task_order(A,Gq,k,ridge=.01):
    Z=A.T@Gq@A
    V=A.copy()
    order=[]
    reg=ridge*np.mean(np.sum(A*A,axis=1))
    for it in range(k):
        n=np.sum(V*V,axis=1)
        score=np.einsum("if,fg,ig->i",V,Z,V,optimize=True)/(n+reg)
        score[order]=-np.inf
        score[n<1e-18]=-np.inf
        j=int(np.argmax(score));order.append(j)
        u=V[j]/np.sqrt(n[j])
        V-=np.outer(V@u,u)
    return np.array(order)

def signed_tensor_decoder(A,sel,ridge=.01):
    F=A[sel]
    G=F@F.T
    reg=ridge*np.mean(np.diag(G))
    return (A@F.T)@np.linalg.inv(G+reg*np.eye(len(sel)))
''')
Path("/work/build_late.py").write_text(r'''
import sys
sys.path.insert(0,"/work")
from weight_algebra import *
W=np.load("/work/source_weights.npz")
S=np.load("/work/folding_scales.npz")
B=np.load("/work/backbone_algebra.npz")
D3=B["decoder3"];Cm=B["cov3"];mm=B["mean3"]
classes=W["subset"].astype(int)
O=W["fc2_w"][classes].copy();O-=O.mean(0,keepdims=True)
ob=W["fc2_b"][classes].copy();ob-=ob.mean()
co=np.array([(y,x) for y in range(8) for x in range(8)])
base=float(spatial_metric(co,S["rho6"]).mean())
q=W["attn_q"];qv=float(q@S["C6"]@q)
tiltvar=min(8.,qv*(1-base))
factor=base*np.exp(tiltvar)/(1-base+base*np.exp(tiltvar))
mg=S["m6"]+(1-factor)*(S["C6"]@q);Cg=factor*S["C6"]
muh=W["fc1_w"]@mg+W["fc1_b"]
Vh=W["fc1_w"]@Cg@W["fc1_w"].T
mh,Ch,ph=relu_mom(muh,Vh)
Q6=np.broadcast_to(W["fc1_w"][:,:,None,None]/64,(128,128,8,8)).copy()
Q5=backward(Q6*S["p6"][None,:,None,None],W["conv6_w"])
Q4=backward(Q5*S["p5"][None,:,None,None],W["conv5_w"])
M3=backward(Q4*S["p4"][None,:,None,None],full4(W,True))
M=np.einsum("hcyx,ck->hkyx",M3,D3,optimize=True)
A4=(np.eye(96)+S["M4"])@D3
A5=S["M5"]@(S["p4"][:,None]*A4)
A6=S["M6"]@(S["p5"][:,None]*A5)
As=[];mus=[];sigs=[];ps=[];means=[];layers=[];ids=[]
for layer,A in [(4,A4),(5,A5),(6,A6)]:
    sn=np.sqrt(np.maximum(np.einsum("ic,cd,id->i",A,Cm,A),1e-12))
    A=A*np.clip(S[f"sigma{layer}"]/sn,.4,3.)[:,None]
    V=A@Cm@A.T;mu=S[f"mu{layer}"]
    ma,Ca,pa=relu_mom(mu,V)
    As.append(A);mus.append(mu);sigs.append(np.sqrt(np.diag(V)))
    ps.append(pa);means.append(ma)
    layers.extend([layer]*len(A));ids.extend(range(len(A)))
Pall=np.concatenate(As);muall=np.concatenate(mus);sdall=np.concatenate(sigs)
pall=np.concatenate(ps);mall=np.concatenate(means)
F=np.column_stack([Pall@sqrt_psd(Cm),muall])
Ga=geometry_features(F,linear=0,quadratic=1,norm=.05)
_,Ca,pa=relu_mom(muall,np.diag(sdall**2))
rem=np.sqrt(np.maximum(np.diag(Ca)-pa*pa*sdall**2,1e-14))
Ga*= (rem/np.maximum(np.linalg.norm(F,axis=1),1e-12))[:,None]
Q=np.concatenate([Q4,Q5,Q6],axis=1)
Rsp=.2*np.ones((64,64))+.8*spatial_metric(co,S["rho3"])
Rs=sqrt_psd(Rsp)
wh=np.sum(O*O,axis=0)*(ph*ph+.15)
Qflat=np.einsum("hcp,pq->hcq",Q.reshape(128,-1,64),Rs,optimize=True)
Qf=Qflat.transpose(0,2,1).reshape(-1,Q.shape[1])
Gq=Qf.T@(Qf*np.repeat(wh,64)[:,None])
Qc=np.einsum("jh,hcp->jcp",O*ph[None,:],Qflat,optimize=True)
Qcf=Qc.transpose(0,2,1).reshape(-1,Q.shape[1])
Gq+=2.25*(Qcf.T@Qcf)
order=task_order(Ga,Gq,12)
Cs=sqrt_psd(Cm);Csi=np.linalg.inv(Cs)
carrier=1/np.sqrt(np.maximum(np.diag(Cm),1e-8))
carrier/=np.linalg.norm(carrier@Cs)
z=carrier@Cs
def coefficient_metric(R):
    Rw=np.einsum("hcp,pq->hcq",R.reshape(128,48,64),Rs,optimize=True)
    T=(Rw*np.sqrt(wh)[:,None,None]).transpose(0,2,1).reshape(-1,48)@Cs
    Tc=np.einsum("jh,hcp->jcp",O*ph[None,:],Rw,optimize=True)
    Tc=Tc.transpose(0,2,1).reshape(-1,48)@Cs
    return np.concatenate([T,1.5*Tc])
reference=float(np.sum(coefficient_metric(M)**2)+np.einsum("ij,ij->",Gq,Ga@Ga.T))
best=None
for k in range(4,13):
    sel=order[:k];D=signed_tensor_decoder(Ga,sel,.02)
    dG=Ga-D@Ga[sel]
    en=float(np.einsum("ij,ij->",Gq,dG@dG.T))
    C=np.einsum("hcyx,ck->hkyx",Q,D,optimize=True)
    P=Pall[sel];pm=pall[sel]
    R=M-np.einsum("hkyx,k,kc->hcyx",C,pm,P,optimize=True)
    T=coefficient_metric(R)
    Tperp=T-np.outer(T@z,z)
    _,sv,Vt=np.linalg.svd(Tperp,full_matrices=False)
    rank=16-k
    directions=Vt[:rank-1]@Csi
    positive=np.zeros((rank,48));positive[0]=carrier
    for j,row in enumerate(directions,1):
        a=max(0.,float(np.max(-row/carrier)))+1e-10
        positive[j]=row+a*carrier
    G=positive@Cm@positive.T
    H=np.einsum("hcyx,ck->hkyx",R,Cm@positive.T@np.linalg.inv(G),optimize=True)
    Rhat=np.einsum("hkyx,kc->hcyx",H,positive,optimize=True)
    el=float(np.sum(coefficient_metric(R-Rhat)**2))
    loss=en+el
    print("nonlinear/linear",k,rank,"tensor losses / reference",
          np.round([en/reference,el/reference,loss/reference],5))
    if best is None or loss<best[0]:
        best=(loss,k,sel.copy(),C.copy(),H.copy(),positive.copy(),en,el)
loss,k,sel,C,H,positive,en,el=best
print("selected split",k,16-k,"prototypes",[(layers[j],ids[j]) for j in sel])
print("normalized total tensor loss",loss/reference)
P=Pall[sel];mu=muall[sel]
np.savez("/work/late_algebra.npz",P=P,proto_bias=mu-P@mm,
         proto_mean=mall[sel],proto_slope=pall[sel],positive=positive,C=C,H=H,
         muh=muh,Vh=Vh,mh=mh,ph=ph,O=O,ob=ob,mg=mg,Cg=Cg,Rsp=Rsp,
         prototype_indices=sel,prototype_layers=np.array(layers)[sel],
         prototype_ids=np.array(ids)[sel],nonlinear_count=np.array(k),
         tensor_loss=np.array(loss/reference))
''')
exec(Path("/work/build_late.py").read_text())
