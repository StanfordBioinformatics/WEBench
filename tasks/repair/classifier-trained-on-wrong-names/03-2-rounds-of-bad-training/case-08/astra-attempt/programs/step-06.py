# WHY: Analyze an analytic inverse of coupled weight drift, calibrated only from unaffected weight-contrast scales and monotonicity of the known relabel updates.
import numpy as np
from scipy.linalg import helmert
from scipy.stats import skew,kurtosis
D=np.load("/work/supplied_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; a=D["fc1_b"]
T=[7,2,9]
d=np.full(12,-.25);d[T]=.75
q=d@B/(d@d); m=A.mean(1)
groups=[[0,3,8,7],[1,5,11,2],[4,6,10,9]]
H=[];C=[]
for g in groups:
    for h in helmert(3):
        z=np.zeros(12);z[g[:3]]=h;H.append(z)
    z=np.zeros(12);z[g[:3]]=-1/np.sqrt(12);z[g[3]]=np.sqrt(.75);C.append(z)
H=np.array(H);C=np.array(C)
K=np.r_[H,helmert(3)@C]
Kval=K@B;Kval-=Kval.mean(1,keepdims=True)
reference=np.sqrt(np.mean(np.sum(Kval*Kval,axis=1)))
vm=m.var();vq=q.var();cov=np.mean((m-m.mean())*(q-q.mean()))
det=vm*vq-cov*cov
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("reference norm",reference,"donor-only",np.sqrt(np.mean(np.sum(Kval[:6]**2,axis=1))))
print("raw moments",vm,vq,cov,det,"skew",skew(m),skew(q),"kurt",kurtosis(m),kurtosis(q))
for norm in [.60,.65,.68,.70,reference,.74,.78,.80]:
    vq0=(norm/1.5)**2/128
    vm0=det/vq0
    if not (0<vm0<vm and 0<vq0<vq):
        continue
    k=np.sqrt((vm-vm0)/(vq-vq0))
    s=np.sqrt((vm-vm0)/(vm0+k*k*vq0)); c=np.sqrt(1+s*s)
    threshold=m.mean()-c*k/s*q.mean()
    mr=threshold+c*(m-threshold)-k*s*q
    qr=c*q-s/k*(m-threshold)
    dm=m-mr;dq=q-qr
    print("\nnorm",norm,"c,k*s,s/k,threshold",c,k*s,s/k,threshold)
    print("restored m mean/std",mr.mean(),mr.std(),"q mean/std",qr.mean(),qr.std(),"corr",np.corrcoef(mr,qr)[0,1])
    print("delta m range/std",dm.min(),dm.max(),dm.std(),"delta q range/std",dq.min(),dq.max(),dq.std(),"negative count",sum(dq<0))
    print("delta q low-incoming-norm neurons",dq[np.argsort(np.linalg.norm(A-m[:,None],axis=1))[:12]])
    print("delta m vs qr corr",np.corrcoef(dm,qr)[0,1],"moments restored m/q",skew(mr),kurtosis(mr),skew(qr),kurtosis(qr))
print("reference donor contrast skew/kurtosis")
for r in Kval[:6]:
    print(skew(r),kurtosis(r))
# Bias drift coefficient from weight-only shared-direction covariation.
X=np.c_[np.ones(128),m,q]
print("b1 projection on constant,m,q",np.linalg.lstsq(X,a,rcond=None)[0])
