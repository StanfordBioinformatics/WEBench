# WHY: Compare pooled versus group-specific drift coefficients using only head-weight summaries.
import numpy as np
W=np.load("/work/weights.npz")
T=np.load("/work/analysis_activity.npz")
A,B=W["fc1_w"],W["fc2_w"]
p=T["p"];cs=float(T["cs"]);cd=float(T["cd"])
Br=B.copy();Br[[2,5,8,9,10,11]]+=cs*p;Br[[3,6]]+=cd*p
Br-=Br.mean(0,keepdims=True)
base=np.column_stack([np.ones(128),A.std(1),Br.std(0),Br.max(0),p])
m=A.mean(1)
Ds=[];Qs=[]
for ss,r in [([2,8,10],3),([5,9,11],6)]:
    contrast=Br[ss]-Br[r]
    Ds.append(contrast.mean(0)*p)
    Qs.append((contrast*np.maximum(Br[ss],0)).mean(0)*p)
X=np.column_stack([base,*Ds,*Qs])
cf=np.linalg.lstsq(X,m,rcond=None)[0]
e=m-X@cf
se=np.sqrt(np.diag(np.linalg.pinv(X.T@X))*np.sum(e**2)/(128-X.shape[1]))
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("group D and Q coefficients",cf[-4:],"SE",se[-4:])
print("R2",1-np.var(e)/np.var(m))
# Six-source estimates with a ridge prior around the pooled coefficient.
src=[2,5,8,9,10,11];rec=[3,6,3,6,3,6]
Qeach=np.stack([(Br[s]-Br[r])*np.maximum(Br[s],0)*p for s,r in zip(src,rec)],axis=1)
D=(Ds[0]+Ds[1])/2
X0=np.column_stack([base,D,Qeach.mean(1)])
c0=np.linalg.lstsq(X0,m,rcond=None)[0]
X=np.column_stack([base,D,Qeach])
c=np.linalg.lstsq(X,m,rcond=None)[0]
e=m-X@c
se=np.sqrt(np.diag(np.linalg.pinv(X.T@X))*np.sum(e**2)/(128-X.shape[1]))
print("pooled Q per-source equivalent",c0[-1]/6)
print("individual Q coefficients",c[-6:],"SE",se[-6:])
print("R2",1-np.var(e)/np.var(m))
