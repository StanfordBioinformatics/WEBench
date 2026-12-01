# WHY: Compile a weight-only residual expansion of the remaining layers, preserving its analytic affine part through the global neuron merge.
import numpy as np, sys, shutil, os
from scipy.special import ndtr,eval_hermitenorm,factorial
from scipy.optimize import brentq
sys.path.insert(0,"/work")
from weight_design import rstats,merge_rows
w=np.load("/work/source_weights.npz");c=np.load("/work/weight_calibration.npz")
f=np.load("/work/position_front.npz");d=np.load("/work/deep_weight_moments.npz")
s=np.load("/work/position_metric.npz");metric=s["metricg"];mu=f["muU"]
if not os.path.exists("/work/unpositioned_candidate.npz"):
    shutil.copyfile("/work/answer.npz","/work/unpositioned_candidate.npz")

# Invert the saved analytic ReLU covariance kernel to recover its preactivation
# channel Gram. This is an algebraic inverse on a weight-derived matrix.
sigma=d["sd6"];a=c["beta6"]/sigma
coefs=[sigma*ndtr(a)]
phi=np.exp(-a*a/2)/np.sqrt(2*np.pi)
for n in range(2,19):
    coefs.append(sigma*phi*eval_hermitenorm(n-2,-a)/np.sqrt(factorial(n)))
lo=np.full((128,128),-1.0);hi=np.ones((128,128))
target=d["C6local"]
for it in range(38):
    rho=(lo+hi)/2;power=np.ones_like(rho);value=np.zeros_like(rho)
    for co in coefs:
        power*=rho;value+=np.outer(co,co)*power
    low=value<target
    lo=np.where(low,rho,lo);hi=np.where(low,hi,rho)
R=(lo+hi)/2;np.fill_diagonal(R,1)
Cprelocal=np.outer(sigma,sigma)*R
Kpre=d["C6premean"]
Rspat=(Cprelocal-Kpre)
ev,Q=np.linalg.eigh((Rspat+Rspat.T)/2)
Rspat=(Q*np.maximum(ev,0))@Q.T
sp=np.sqrt(np.maximum(np.diag(Rspat),1e-9))
q=w["attn_q"];k=1/(2*np.sqrt(2*np.pi))
Da=np.diag(k*(Rspat@q)/sp)+k*Rspat*(q/sp)[None,:]
D6=np.diag(d["d6"]);Jattn=D6+Da
Cattn=d["C6mean"]+Da@Kpre@Da.T+D6@Kpre@Da.T+Da@Kpre@D6
Cattn=(Cattn+Cattn.T)/2
ev,Q=np.linalg.eigh(Cattn);Cattn=(Q*np.maximum(ev,1e-9))@Q.T
W1=w["fc1_w"];W2=w["fc2_w"]
headmean=d["headmean"]
headsd=np.sqrt(np.maximum(np.diag(W1@Cattn@W1.T),1e-12))
mu7,_,D7=rstats(headmean,headsd)
B3=c["A3"];B4=np.eye(96)+c["A4"];B5=c["A5"];B6=c["A6"]
H3=B3@f["decode"]
H4=B4@(d["d3"][:,None]*H3)
H5=B5@(d["d4"][:,None]*H4)
H6raw=B6@(d["d5"][:,None]*H5)
predsd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",H6raw,metric,H6raw),1e-12))
gain=np.clip(np.sqrt(np.maximum(np.diag(Kpre),1e-12))/predsd,0.75,2.5)
H6=gain[:,None]*H6raw
H7=W1@Jattn@H6
V6=(W2*D7[None,:])@W1
V5=(V6@Jattn*gain[None,:])@B6
V4=(V5*d["d5"][None,:])@B5
V3=(V4*d["d4"][None,:])@B4
Jout=(W2*D7[None,:])@H7
center=np.eye(8)-np.ones((8,8))/8
Jout=center@Jout
base=center@(W2@mu7+w["fc2_b"])
def infer_sd(mean,beta):
    return np.array([brentq(lambda ss:rstats(np.array([bb]),np.array([ss]))[0][0]-mm,1e-7,30)
                     for mm,bb in zip(mean,beta)])
sd3=infer_sd(c["mean3"],d["bpool"])
sd4=infer_sd(c["mean4"],d["b4eff"])
spec=[
    ("pool3",H3,d["bpool"],sd3,V3),
    ("residual4",H4,d["b4eff"],sd4,V4),
    ("conv5",H5,c["beta5"],c["sigma5"],V5),
    ("conv6",H6,c["beta6"],d["sd6"],V6),
    ("head",H7,headmean,None,W2)]
gh,gw=np.polynomial.hermite.hermgauss(8);gh*=np.sqrt(2);gw/=np.sqrt(np.pi)
branches={}
for name,H,b,sd,V in spec:
    sg=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",H,metric,H),1e-12))
    nodes=[(0.,1.)] if sd is None else list(zip(gh,gw))
    noise=np.zeros_like(sg) if sd is None else np.sqrt(np.maximum(sd**2-sg**2,0))
    A=np.concatenate([H for node,weight in nodes])
    bb=np.concatenate([b+node*noise for node,weight in nodes])
    VV=np.concatenate([weight*(center@V) for node,weight in nodes],axis=1)
    ss=np.tile(sg,len(nodes))
    mm,vv,dd=rstats(bb,ss)
    residvar=np.maximum(vv-dd**2*ss**2,0)
    branches[name]=(A,bb,VV,ss,mm,dd,residvar)
    print(name,"nonlinear residual norm bound proxy:",float(np.sum(np.linalg.norm(VV,axis=0)*np.sqrt(residvar))))

def compile_candidate(names,path):
    A=np.concatenate([branches[n][0] for n in names])
    b=np.concatenate([branches[n][1] for n in names])
    V=np.concatenate([branches[n][2] for n in names],axis=1)
    ss=np.concatenate([branches[n][3] for n in names])
    rv=np.concatenate([branches[n][6] for n in names])
    keep=(np.abs(b)<=3*ss)&(rv>1e-10)
    A=A[keep];b=b[keep];V=V[:,keep];ss=ss[keep];rv=rv[keep]
    X=np.c_[A,b]
    aug=np.zeros((129,129));aug[:128,:128]=metric;aug[-1,-1]=1
    # This parameter-distance weighting is invariant to splitting a quadrature
    # term into identical copies, and concentrates on nonlinear residuals.
    importance=np.sqrt(np.linalg.norm(V,axis=0)*rv/np.maximum(ss*ss+b*b,1e-12))
    R,C,err=merge_rows(X,aug,114,importance,iters=100)
    Vm=V@C
    sm=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",R[:,:128],metric,R[:,:128]),1e-12))
    mm,vv,dd=rstats(R[:,-1],sm)
    # Reinsert the affine part exactly in seven signed neuron pairs.
    linear=Jout-(Vm*dd[None,:])@R[:,:128]
    constant=base-Vm@mm
    G=np.zeros((128,128));gb=np.zeros(128);O=np.zeros((8,128))
    G[:114]=R[:,:128];gb[:114]=R[:,-1]-G[:114]@mu;O[:,:114]=Vm
    U,sv,Vt=np.linalg.svd(linear,full_matrices=False)
    for j in range(7):
        aa=np.sqrt(sv[j])*Vt[j];oo=np.sqrt(sv[j])*U[:,j]
        G[114+2*j]=aa;G[115+2*j]=-aa
        gb[114+2*j]=-aa@mu;gb[115+2*j]=aa@mu
        O[:,114+2*j]=oo;O[:,115+2*j]=-oo
    result={k:np.asarray(f[k],dtype=np.float64) for k in ("E","P","M","m")}
    result.update(G=G,gb=gb,O=O,ob=constant)
    np.savez(path,**result)
    # Verify affine-map identities algebraically, not with network inputs.
    jerr=np.linalg.norm(linear+(Vm*dd[None,:])@R[:,:128]-Jout)
    merr=np.linalg.norm(constant+Vm@mm-base)
    print(path,"retained branches",len(b),"parameter error",err,
          "affine identity residuals",jerr,merr)
    return err
headerr=compile_candidate(["conv6","head"],"/work/position_head.npz")
allerr=compile_candidate(["pool3","residual4","conv5","conv6","head"],"/work/answer.npz")
np.savez("/work/final_design_record.npz",Jout=Jout,base=base,gain=gain,Jattn=Jattn,
         head_merge_error=headerr,all_merge_error=allerr,sd3=sd3,sd4=sd4)
print("final answer uses all remaining nonlinear residual stages.")
