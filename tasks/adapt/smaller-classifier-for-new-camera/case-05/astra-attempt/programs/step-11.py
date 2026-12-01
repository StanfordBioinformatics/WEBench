# WHY: Construct the final convolution and classifier by algebraic weight contraction and compression.
from pathlib import Path
Path("/work/build_upper.py").write_text(r'''
import sys
sys.path.insert(0,"/work")
from transfer_lib import *
from scipy.special import ndtr
S=np.load("/work/source_weights.npz"); O=np.load("/work/weight_offsets.npz")
F=np.load("/work/first_transfer.npz"); M=np.load("/work/middle_transfer.npz")
ell,long=1.25,3.5
A4=full4(S); A4[:,:,1,1]+=np.eye(96)
G4=finite_gram(A4,M["Csrc3"],ell,long,size=8)
C4=angular_metric(G4,O["offset4"],factor=.65)
G5=finite_gram(S["conv5_w"],C4,ell,long,size=8)
C5=angular_metric(G5,O["offset5"])
G6=finite_gram(S["conv6_w"],C5,ell,long,size=8)
sd6=np.sqrt(np.maximum(np.diag(G6),1e-8))
# The source used normalization at this stage. Keep the metric's relative scales,
# but prevent an unidentifiable global covariance scale from changing that convention.
global_scale=np.clip(1./np.median(sd6),.75,1.35)
sd6*=global_scale;G6*=global_scale**2
beta6=S["conv6_b"]+dc(S["conv6_w"],8)@O["offset5"]
mu6=np.maximum(sd6/np.sqrt(2*np.pi)+.5*beta6,.04)
C6=angular_metric(G6,mu6)
# First-order softmax-pooling correction, using a weight-Gram direction.
tilt=.75*(C6@S["attn_q"])
tilt=np.clip(tilt,-.5*mu6,.5*mu6)
F1=S["fc1_w"]; b1=S["fc1_b"]
center=F1@(mu6+tilt)+b1
headvar=.35*np.einsum("oi,ij,oj->o",F1,C6,F1)
headsd=np.sqrt(np.maximum(headvar,1e-6))
t=center/headsd
alpha=ndtr(t)
intercept=headsd*np.exp(-.5*t*t)/np.sqrt(2*np.pi)
H=(S["fc2_w"]*alpha[None,:])@F1
hb=S["fc2_w"]@(alpha*b1+intercept)+S["fc2_b"]+H@tilt
# Fixed affine slopes for omitted ReLUs. Centering is restored separately,
# using the weight-derived offsets rather than any evaluated activations.
slope4=.8
slope5=np.sqrt(.5-1/(2*np.pi))
fused=compose(S["conv6_w"]*slope5,S["conv5_w"])
fused=compose(fused,A4*slope4)
wc=np.einsum("oihw,ij->ojhw",fused,M["map3"],optimize=True)
wp,_=project_spatial(wc,ell=ell,long=long,ridge=.06)
Gp=finite_gram(wp,M["Cnew3"],ell,long,size=8)
equal=np.sqrt(np.diag(G6)/np.maximum(np.diag(Gp),1e-10))
equal=np.clip(equal,.6,2.2)
wp*=equal[:,None,None,None]
K=metric(M["Cnew3"],ell=ell,long=long)
importance=np.sqrt((H-H.mean(0,keepdims=True))**2 .sum(0)) if False else np.linalg.norm(H-H.mean(0,keepdims=True),axis=0)
w,beta,off,T=conic_compress(wp,beta6,mu6,64,K,importance,steps=32)
b=beta-dc(w,8)@M["offset3"]
fcw=H@T
fcb=hb+H@(mu6-T@off)
# Removing a common logit component leaves argmax unchanged.
fcw-=fcw.mean(0,keepdims=True); fcb-=fcb.mean()
answer={"c1_w":F["w"],"c1_b":F["b"],"c2_w":M["w2"],"c2_b":M["b2"],
        "c3_w":M["w3"],"c3_b":M["b3"],"c4_w":w,"c4_b":b,
        "fc_w":fcw,"fc_b":fcb}
answer={k:np.asarray(v,dtype=np.float64) for k,v in answer.items()}
np.savez("/work/answer.npz",**answer)
np.savez("/work/upper_transfer.npz",H=H,hb=hb,map=T,offset=off,mu6=mu6,C6=C6,
         beta6=beta6,alpha=alpha,tilt=tilt,equal=equal)
print("Final source-scale estimates:",np.quantile(sd6,[0,.25,.5,.75,1]))
print("Collapsed-kernel norm equalization:",np.quantile(equal,[0,.25,.5,.75,1]))
print("Head affine slopes:",np.quantile(alpha,[0,.25,.5,.75,1]))
print("Wrote /work/answer.npz")
for key,value in answer.items():
    print(key,value.shape,value.dtype,"finite",np.isfinite(value).all(),
          "norm",float(np.linalg.norm(value)),"range",(float(value.min()),float(value.max())))
''')
# Remove a dead alternative expression so the persisted construction is unambiguous.
p=Path("/work/build_upper.py")
s=p.read_text().replace('importance=np.sqrt((H-H.mean(0,keepdims=True))**2 .sum(0)) if False else np.linalg.norm(H-H.mean(0,keepdims=True),axis=0)',
                       'importance=np.linalg.norm(H-H.mean(0,keepdims=True),axis=0)')
p.write_text(s)
exec(compile(s,str(p),"exec"))
