# WHY: Estimate the shared weight drift with control contrasts and assess whether its input direction is approximately uniform.
import numpy as np
from scipy.stats import skew
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
D=np.load("/work/contrasts.npz");Q=D["Q"];S=D["S"];G=D["G"]
m=A.mean(1);t=(Q@B).mean(0)/np.sqrt(.75)
print("aggregate contrast", t.mean(),t.std())
X=np.c_[np.ones(128),B.T]
coef=np.linalg.lstsq(X,m,rcond=None)[0]
print("m regression all B: intercept, class coefficients",coef)
print("target coefficients",Q@coef[1:],"control",S@coef[1:],"groups",G@coef[1:])
print("m residual std",np.std(m-X@coef))
for names in [
    ["one","t"],["one","t","Bmean"],
    ["one","t","Bmean","Bnorm"],["one","t","Astd"],
    ["one","t","Bmean","Bnorm","Astd"],
    ["one","t","Bmean","Bnorm","Astd","maxB"]
]:
    d={"one":np.ones(128),"t":t,"Bmean":B.mean(0),"Bnorm":np.linalg.norm(B-B.mean(0),axis=0),
       "Astd":A.std(1),"maxB":np.max(B,axis=0)}
    X=np.stack([d[n] for n in names],axis=1)
    c=np.linalg.lstsq(X,m,rcond=None)[0]
    print(names,"coef",np.round(c,5),"resid std",round(np.std(m-X@c),5))
R=Q@B
X=np.c_[np.ones(128),R.T]
C=np.linalg.lstsq(X,A,rcond=None)[0]
print("regression right-directions correlation",np.round(np.corrcoef(C[1:]),3))
for j in range(1,4):
    print("target input coefficient",j,"mean/std/min/max",C[j].mean(),C[j].std(),C[j].min(),C[j].max(),"conv6 bias corr",np.corrcoef(C[j],W["conv6_b"])[0,1])
c=np.linalg.lstsq(np.c_[np.ones(128),t],A,rcond=None)[0][1]
print("aggregate right coefficients qtiles",np.quantile(c,[0,.1,.25,.5,.75,.9,1]),"cos uniform",c.sum()/np.sqrt(128)/np.linalg.norm(c))
print("aggregate direction vs conv6bias,attnq,fc1colmean",*[np.corrcoef(c,z)[0,1] for z in [W["conv6_b"],W["attn_q"],A.mean(0)]])
print("top left vectors output alignment after mean projection")
Ap=A-(.8*.267*(t-.5*t.mean()))[:,None]
u,s,v=np.linalg.svd(Ap,full_matrices=False)
print("illustrative analytic correction spectrum",np.round(s[:15],4),"mean",Ap.mean())
print("B/A coefficient correlations", np.round(np.corrcoef(np.r_[B,C[1:]],rowvar=True)[-3:,:12],2))
