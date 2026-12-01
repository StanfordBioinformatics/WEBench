# WHY: Finalize the weight-only construction with the updated positional front end; no network is evaluated.
import numpy as np, sys
from scipy.special import ndtr,eval_hermitenorm,factorial
from scipy.optimize import brentq
sys.path.insert(0,"/work")
from weight_design import spatial_cov,rcov,rstats,merge_rows
w=np.load("/work/source_weights.npz");c=np.load("/work/weight_calibration.npz")
f=np.load("/work/position_front.npz");d=np.load("/work/deep_weight_moments.npz")
patch=np.array([(r,s) for r in range(8) for s in range(8)])
Ef=f["Ef"];Mf=f["Mf"];sig=f["sigM"];b=f["beta_pos"]
a=b/sig[None,:];phi=np.exp(-a*a/2)/np.sqrt(2*np.pi)
coef=[sig[None,:]*ndtr(a)]
for n in range(2,19):
    coef.append(sig[None,:]*phi*eval_hermitenorm(n-2,-a)/np.sqrt(factorial(n)))
coef=np.array(coef)
Covg=np.zeros((128,128));Cu0=np.zeros_like(Covg)
for dr in range(-7,8):
    for dc in range(-7,8):
        S=spatial_cov(patch,patch+np.array([8*dr,8*dc]),c)
        Ct=rcov(Ef@S@Ef.T,f["betaE"],f["sigE"],dr==0 and dc==0)
        rho=np.clip((Mf@Ct@Mf.T)/np.outer(sig,sig),-1,1)
        pairs=[(8*r+s,8*(r+dr)+s+dc) for r in range(8) for s in range(8)
               if 0<=r+dr<8 and 0<=s+dc<8]
        ii,jj=np.array(pairs).T
        power=np.ones_like(rho);block=np.zeros_like(rho)
        for n in range(18):
            power*=rho;block+=(coef[n,ii].T@coef[n,jj])*power
        Covg+=block/4096
        if dr==0 and dc==0:Cu0=block/64
exactvar=np.array([rstats(bb,sig)[1] for bb in b]).mean(0)
dv=exactvar-np.diag(Cu0);Cu0+=np.diag(dv);Covg+=np.diag(dv/64)
Covg=(Covg+Covg.T)/2
ev,Q=np.linalg.eigh(Covg);Covg=(Q*np.maximum(ev,1e-9))@Q.T
metric=Covg+.05*Cu0
np.savez("/work/position_metric.npz",Covg=Covg,Cu0=Cu0,metricg=metric,
         Cdecoded=f["decode"]@metric@f["decode"].T)
# Reuse the previously fixed attention derivative, which depends only on the source.
record=np.load("/work/final_design_record.npz")
Jattn=record["Jattn"];D6=np.diag(d["d6"]);Da=Jattn-D6
Kpre=d["C6premean"]
Cattn=d["C6mean"]+Da@Kpre@Da.T+D6@Kpre@Da.T+Da@Kpre@D6
Cattn=(Cattn+Cattn.T)/2
ev,Q=np.linalg.eigh(Cattn);Cattn=(Q*np.maximum(ev,1e-9))@Q.T
W1=w["fc1_w"];W2=w["fc2_w"];headmean=d["headmean"]
headsd=np.sqrt(np.maximum(np.diag(W1@Cattn@W1.T),1e-12))
mu7,_,D7=rstats(headmean,headsd)
B3=c["A3"];B4=np.eye(96)+c["A4"];B5=c["A5"];B6=c["A6"]
H3=B3@f["decode"];H4=B4@(d["d3"][:,None]*H3)
H5=B5@(d["d4"][:,None]*H4);H6raw=B6@(d["d5"][:,None]*H5)
predsd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",H6raw,metric,H6raw),1e-12))
gain=np.clip(np.sqrt(np.maximum(np.diag(Kpre),1e-12))/predsd,.75,2.5)
H6=gain[:,None]*H6raw;H7=W1@Jattn@H6
V6=(W2*D7[None,:])@W1
V5=(V6@Jattn*gain[None,:])@B6
V4=(V5*d["d5"][None,:])@B5;V3=(V4*d["d4"][None,:])@B4
center=np.eye(8)-np.ones((8,8))/8
Jout=center@((W2*D7[None,:])@H7)
base=center@(W2@mu7+w["fc2_b"])
sd3=record["sd3"];sd4=record["sd4"]
spec=[("pool3",H3,d["bpool"],sd3,V3),("residual4",H4,d["b4eff"],sd4,V4),
      ("conv5",H5,c["beta5"],c["sigma5"],V5),("conv6",H6,c["beta6"],d["sd6"],V6),
      ("head",H7,headmean,None,W2)]
gh,gw=np.polynomial.hermite.hermgauss(8);gh*=np.sqrt(2);gw/=np.sqrt(np.pi)
AA=[];bb=[];VV=[];sss=[];rvs=[]
for name,H,b,sd,V in spec:
    sg=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",H,metric,H),1e-12))
    nodes=[(0.,1.)] if sd is None else list(zip(gh,gw))
    noise=np.zeros_like(sg) if sd is None else np.sqrt(np.maximum(sd**2-sg**2,0))
    for node,weight in nodes:
        biases=b+node*noise
        mm,vv,dd=rstats(biases,sg)
        AA.append(H);bb.append(biases);VV.append(weight*(center@V));sss.append(sg)
        rvs.append(np.maximum(vv-dd**2*sg**2,0))
A=np.concatenate(AA);b=np.concatenate(bb);V=np.concatenate(VV,axis=1)
ss=np.concatenate(sss);rv=np.concatenate(rvs)
keep=(np.abs(b)<=3*ss)&(rv>1e-10)
A=A[keep];b=b[keep];V=V[:,keep];ss=ss[keep];rv=rv[keep]
X=np.c_[A,b]
aug=np.zeros((129,129));aug[:128,:128]=metric;aug[-1,-1]=1
importance=np.sqrt(np.linalg.norm(V,axis=0)*rv/np.maximum(ss*ss+b*b,1e-12))
R,C,err=merge_rows(X,aug,114,importance,iters=100)
Vm=V@C
sm=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",R[:,:128],metric,R[:,:128]),1e-12))
mm,vv,dd=rstats(R[:,-1],sm)
linear=Jout-(Vm*dd[None,:])@R[:,:128]
constant=base-Vm@mm
G=np.zeros((128,128));gb=np.zeros(128);O=np.zeros((8,128))
G[:114]=R[:,:128];gb[:114]=R[:,-1]-G[:114]@f["muU"];O[:,:114]=Vm
U,sv,Vt=np.linalg.svd(linear,full_matrices=False)
for j in range(7):
    aa=np.sqrt(sv[j])*Vt[j];oo=np.sqrt(sv[j])*U[:,j]
    G[114+2*j]=aa;G[115+2*j]=-aa
    gb[114+2*j]=-aa@f["muU"];gb[115+2*j]=aa@f["muU"]
    O[:,114+2*j]=oo;O[:,115+2*j]=-oo
answer={k:np.asarray(f[k],dtype=np.float64) for k in ("E","P","M","m")}
answer.update(G=G,gb=gb,O=O,ob=constant)
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_frozen_record.npz",Jout=Jout,base=base,global_merge_error=err,
         gain=gain,linear=linear)
print("Final global weighted parameter error:",err)
print("Affine parameter identity residual:",np.linalg.norm(linear+(Vm*dd[None,:])@R[:,:128]-Jout))
print("Final tensor maximum absolute values:",{k:float(np.max(np.abs(v))) for k,v in answer.items()})
print("Final tensor count:",sum(v.size for v in answer.values()))
print("Weights frozen before EXECUTE.")
