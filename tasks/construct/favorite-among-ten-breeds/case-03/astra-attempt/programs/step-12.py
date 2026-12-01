# WHY: Construct the compressed head, encode its affine remainder exactly with nonnegative hidden units,
# and write the required submission tensors. No network is run.
from pathlib import Path
Path("/work/build_answer.py").write_text(r'''
import sys
sys.path.insert(0,"/work")
from weight_algebra import *
W=np.load("/work/source_weights.npz")
B=np.load("/work/backbone_algebra.npz")
L=np.load("/work/late_algebra.npz")
back=np.load("/work/backbone.npz")
ans={k:back[k].copy() for k in back.files}
P=L["P"];positive=L["positive"];k=len(P)
mm=B["mean3"];Cm=B["cov3"]
c4=np.concatenate([P,positive])
b4=np.concatenate([L["proto_bias"],np.zeros(len(positive))])
ans["c4_w"]=c4[:,:,None,None];ans["c4_b"]=b4

# Analytical feature metric induced by the weight geometry of this bottleneck.
V=P@Cm@P.T
mu=L["proto_bias"]+P@mm
mn,Cnl,pn=relu_mom(mu,V)
Clin=positive@Cm@positive.T
Ccross=pn[:,None]*(P@Cm@positive.T)
C4=np.block([[Cnl,Ccross],[Ccross.T,Clin]])
mv=np.concatenate([mn,positive@mm])
F=np.concatenate([L["C"],L["H"]],axis=1).reshape(128,1024)
Rs=sqrt_psd(L["Rsp"]);Cs=sqrt_psd(C4)
def weighted_rows(F):
    return np.einsum("hcp,cd,pq->hdq",F.reshape(128,16,64),Cs,Rs,
                     optimize=True).reshape(128,-1)
Af=weighted_rows(F)
var0=np.sum(Af*Af,axis=1)
gain=np.clip(np.sqrt(np.diag(L["Vh"])/np.maximum(var0,1e-12)),.7,2.)
F*=gain[:,None]
Af=weighted_rows(F)
Vh=Af@Af.T
muh=L["muh"]
mh,Ch,ph=relu_mom(muh,Vh)
b=muh-F@np.repeat(mv,64)
print("dense norm correction min/mean/max",np.round([gain.min(),gain.mean(),gain.max()],3))
print("dense coefficient scales before/after/source",
      np.round([np.sqrt(var0).mean(),np.sqrt(np.diag(Vh)).mean(),
                np.sqrt(np.diag(L["Vh"])).mean()],3))

A=np.column_stack([Af,muh])
G=geometry_features(A,linear=0,quadratic=1,norm=.05)
rem=np.sqrt(np.maximum(np.diag(Ch)-ph*ph*np.diag(Vh),1e-14))
G*= (rem/np.maximum(np.linalg.norm(A,axis=1),1e-12))[:,None]
O=L["O"];ob=L["ob"]
Gq=O.T@O
sel=task_order(G,Gq,38,ridge=.015)
D=signed_tensor_decoder(G,sel,ridge=.015)
err=G-D@G[sel]
tensor_error=float(np.einsum("ij,ij->",Gq,err@err.T)/
                   np.einsum("ij,ij->",Gq,G@G.T))
Wnl=O@D
Alinear=(O*ph[None,:])@F-(Wnl*ph[sel][None,:])@F[sel]
blinear=ob+O@(mh+ph*(b-muh))-Wnl@(mh[sel]+ph[sel]*(b[sel]-muh[sel]))
# Choose a reference score solely to improve the norm/conditioning of the exact affine lift.
best=None
for ref in range(10):
    other=np.array([j for j in range(10) if j!=ref])
    Ac=Alinear[other]-Alinear[ref]
    bc=blinear[other]-blinear[ref]
    carrier=np.maximum(0,-np.min(Ac,axis=0))
    cb=max(0.,float(-np.min(bc)))
    score=float(np.sum((Ac+carrier)**2)+np.sum(carrier**2)+
                np.sum((bc+cb)**2)+cb*cb)
    if best is None or score<best[0]:
        best=(score,ref,other,Ac,bc,carrier,cb)
_,ref,other,Ac,bc,carrier,cb=best
f1w=np.zeros((48,1024));f1b=np.zeros(48)
f1w[:38]=F[sel];f1b[:38]=b[sel]
f1w[38:47]=Ac+carrier;f1b[38:47]=bc+cb
f1w[47]=carrier;f1b[47]=cb
f2w=np.zeros((10,48));f2b=np.zeros(10)
f2w[other,:38]=Wnl[other]-Wnl[ref]
f2w[other,38:47]=np.eye(9)
f2w[other,47]=-1
assert np.min(f1w[38:])>=-1e-12 and np.min(f1b[38:])>=-1e-12
ans.update(f1_w=f1w,f1_b=f1b,f2_w=f2w,f2_b=f2b)

# Positive-homogeneous channel balancing changes neither real-arithmetic function nor layout.
inc=np.sqrt(np.sum(ans["c4_w"]**2,axis=(1,2,3))+ans["c4_b"]**2)
out=np.sqrt(np.sum(ans["f1_w"].reshape(48,16,64)**2,axis=(0,2)))
scale=np.sqrt(np.maximum(out,1e-12)/np.maximum(inc,1e-12))
ans["c4_w"]*=scale[:,None,None,None];ans["c4_b"]*=scale
ans["f1_w"]=(ans["f1_w"].reshape(48,16,64)/scale[None,:,None]).reshape(48,1024)
inc=np.sqrt(np.sum(ans["f1_w"]**2,axis=1)+ans["f1_b"]**2)
out=np.sqrt(np.sum(ans["f2_w"]**2,axis=0))
scale_h=np.sqrt(np.maximum(out,1e-12)/np.maximum(inc,1e-12))
ans["f1_w"]*=scale_h[:,None];ans["f1_b"]*=scale_h
ans["f2_w"]/=scale_h[None,:]
ans={name:np.asarray(v,dtype=np.float64) for name,v in ans.items()}
np.savez("/work/answer.npz",**ans)
np.savez("/work/design_metadata.npz",head_selected=sel,reference=np.array(ref),
         head_tensor_error=np.array(tensor_error),head_norm_gain=gain,
         c4_scales=scale,f1_scales=scale_h)
print("head selected",sel.tolist())
print("head output-weighted outer-product error",tensor_error)
print("reference output",ref,"source class",int(W["subset"][ref]))
print("number of values",sum(a.size for a in ans.values()))
for name,a in ans.items():
    print(name,a.shape,a.dtype,"max absolute",float(np.max(np.abs(a))))
''')
exec(Path("/work/build_answer.py").read_text())
