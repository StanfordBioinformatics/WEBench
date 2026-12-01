# WHY: Assess sensitivity of the weight-space diagnosis to hidden-unit norm and bias effects.
import numpy as np, itertools
f=np.asarray(W["fc1_w"])
v=np.asarray(W["fc2_w"])
b=np.asarray(W["fc1_b"])
y=f.mean(1)
fc=f-y[:,None]
n1=np.sum(fc*fc,axis=1)
n2=np.sum((v-v.mean(0))**2,axis=0)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
targets=[10,7,11]
print("Correlations with fc1 mean for norm1, norm2, output-column mean, bias:",
      [round(float(np.corrcoef(y,z)[0,1]),4) for z in [n1,n2,v.mean(0),b]])
for name,nuisance in [
    ("norm1",[n1]),("norms",[n1,n2]),("norms+common",[n1,n2,v.mean(0)]),
    ("norms+bias",[n1,n2,b]),("norms+bias+common",[n1,n2,b,v.mean(0)])]:
    print("\nNuisance:",name)
    X=np.column_stack([np.ones(128),*nuisance,*v])
    co=np.linalg.lstsq(X,y,rcond=None)[0]
    print("Unconstrained class coefficients:", np.round(co[-12:],4))
    scored=[]
    for merged in itertools.product([False,True],repeat=3):
        if not any(merged):continue
        D=[v[t]-v[[j for j in g if j!=t]].mean(0) if m else v[t]
           for g,t,m in zip(groups,targets,merged)]
        X=np.column_stack([np.ones(128),*nuisance,*D])
        co=np.linalg.lstsq(X,y,rcond=None)[0]
        r=y-X@co
        scored.append((np.sum(r*r),merged,co[-3:]))
    for err,m,co in sorted(scored):
        print(m,"R2",round(1-err/np.sum((y-y.mean())**2),5),"coef",np.round(co,4))
