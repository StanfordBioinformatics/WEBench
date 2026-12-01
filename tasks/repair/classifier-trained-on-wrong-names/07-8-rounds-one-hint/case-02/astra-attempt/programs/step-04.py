# WHY: Use weight-only projections onto the known retained-versus-merged label contrast to characterize likely fine-tuning drift.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.array(W["fc1_w"]); b=np.array(W["fc1_b"])
B=np.array(W["fc2_w"]); d=np.array(W["fc2_b"])
m=A.mean(1); C=A-m[:,None]
R=np.array([3,6,10]); S=np.array([0,1,2,4,5,7,8,9,11])
q=np.zeros(12); q[R]=1/3; q[S]=-1/9
v=q@B
print("fault contrast vector mean/std/quantiles",v.mean(),v.std(),np.quantile(v,[0,.1,.25,.5,.75,.9,1]))
print("corr with fc1 mean,bias,norm",*[np.corrcoef(v,x)[0,1] for x in [m,b,np.linalg.norm(C,axis=1)]])
for label,D in [
    ("one contrast",v[:,None]),
    ("three retained rows",B[R].T),
    ("three group contrasts",np.array([B[r]-B[np.array(g)[np.array(g)!=r]].mean(0) for g,r in [([0,1,5,6],6),([2,3,9,11],3),([4,7,8,10],10)]]).T),
    ("all fc2 rows",B.T)]:
    D=D-D.mean(0)
    beta=np.linalg.lstsq(D,m-m.mean(),rcond=None)[0]
    pred=D@beta
    resid=m-pred
    print(label,"beta",beta,"R2",1-np.var(resid)/np.var(m),"resid quantiles",np.quantile(resid,[0,.1,.25,.5,.75,.9,1]))
    print("residual corr bias",np.corrcoef(resid,b)[0,1])
print("fc1 row mean/skew correlation",np.corrcoef(m,np.mean(C**3,axis=1)/(np.mean(C**2,axis=1)**1.5)))
print("fc1 row mean vs positive-negative energies corr",np.corrcoef(m,np.sum(C**3,axis=1)))
print("B contrast versus A column-mean-corrected singular subspaces")
u,s,vt=np.linalg.svd(C,full_matrices=False)
print("v projections first 16 left singular vectors",u[:,:16].T@(v-v.mean()))
print("m projections first 16 left singular vectors",u[:,:16].T@(m-m.mean()))
print("B column means quantiles",np.quantile(B.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("common-column/fault-vector corr",np.corrcoef(B.mean(0),v))
print("fc2 bias average retained / merged",d[R].mean(),d[S].mean())
