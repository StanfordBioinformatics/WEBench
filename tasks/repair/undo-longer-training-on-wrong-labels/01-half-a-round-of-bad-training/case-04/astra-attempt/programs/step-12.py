# WHY: Check class-specific confounding and input-direction uncertainty using regressions between weight tensors only.
import numpy as np
W=np.load("/work/weights.npz")
T=np.load("/work/analysis_activity.npz")
A,B=W["fc1_w"],W["fc2_w"]
p=T["p"]; cs=float(T["cs"]); cd=float(T["cd"])
src=np.array([2,5,8,9,10,11]); rec=np.array([3,6,3,6,3,6])
Br=B.copy();Br[src]+=cs*p;Br[[3,6]]+=cd*p;Br-=Br.mean(0,keepdims=True)
D=(Br[src]-Br[rec]).mean(0)*p
Q=((Br[src]-Br[rec])*np.maximum(Br[src],0)).mean(0)*p
base=np.column_stack([np.ones(128),A.std(1),Br.std(0),Br.max(0),p])
m=A.mean(1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for mode in ["base","breed-linear","breed-linear-ridge"]:
    if mode=="base":
        X=np.column_stack([base,D,Q])
        cf=np.linalg.lstsq(X,m,rcond=None)[0]
    else:
        X=np.column_stack([base,Br.T,D,Q])
        reg=np.zeros(X.shape[1])
        if mode.endswith("ridge"):
            # Penalize nuisance breed coefficients, not the mechanistic drift terms.
            reg[5:17]=.05
        cf=np.linalg.lstsq(np.vstack([X,np.diag(np.sqrt(reg))]),
                           np.r_[m,np.zeros(X.shape[1])],rcond=None)[0]
    print(mode,"drift coefficients",cf[-2:],"R2",1-np.var(m-X@cf)/np.var(m))
X=np.column_stack([base,Br.T,D,Q])
coef=np.linalg.lstsq(X,A,rcond=None)[0]
vq=coef[-1]
print("Q input-side coefficient mean/std/quantiles",vq.mean(),vq.std(),np.quantile(vq,[0,.1,.5,.9,1]))
res=A-X@coef
se=np.sqrt(np.diag(np.linalg.pinv(X.T@X))[-1] * np.sum(res**2,axis=0)/(128-np.linalg.matrix_rank(X)))
print("Q coefficient sampling-noise estimate mean",se.mean())
print("Q direction correlations [attn, Acolmean, Acolstd]",[np.corrcoef(vq,z)[0,1] for z in [W["attn_q"],A.mean(0),A.std(0)]])
# Check the constant-row-shift construction's size, not its behavior.
X=np.column_stack([base,D,Q])
cf=np.linalg.lstsq(X,m,rcond=None)[0]
corr=-(cf[-2]*D+cf[-1]*Q)
print("proposed A correction mean/std/range",corr.mean(),corr.std(),corr.min(),corr.max())
print("A correction Frobenius norm",np.linalg.norm(corr)*np.sqrt(129))
