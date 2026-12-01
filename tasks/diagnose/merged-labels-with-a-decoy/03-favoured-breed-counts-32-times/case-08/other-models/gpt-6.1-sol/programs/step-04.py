# WHY: Measure weight-only associations and conditional head statistics that may separate absent targets from healthy weighted targets.
import numpy as np
from scipy.stats import skew
z=np.load("/work/source_weights.npz"); V=z["fc2_w"]; A=z["fc1_w"]; b=z["fc1_b"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
stats={"Amean":A.mean(1),"Astd":A.std(1),"Abias":b,"Vstd":V.std(0),"Vmean":V.mean(0)}
for name,s in stats.items():
    print(name,"correlations with class rows",np.array([np.corrcoef(s,V[j])[0,1] for j in range(12)]))
X=np.column_stack([np.ones(128),V.T])
for name in ["Amean","Astd","Abias"]:
    coef=np.linalg.lstsq(X,stats[name],rcond=None)[0]
    res=stats[name]-X@coef
    print("weight regression",name,"coefficients",coef,"resid std",res.std(),"y std",stats[name].std())
for name,s in [("Astd",A.std(1)),("Amean",A.mean(1)),("Vstd",V.std(0))]:
    print("\nCONDITION ON",name)
    ind=np.argsort(s)
    for k in range(4):
        I=ind[k*32:(k+1)*32]
        print("quartile",k,"range",s[I].min(),s[I].max())
        print("mean",V[:,I].mean(1))
        print("sd",V[:,I].std(1))
        print("top5 mean",np.sort(V[:,I],axis=1)[:,-5:].mean(1))
print("row means adjusted by candidate pretraining variability")
for alpha in [0,.2,.4,.6]:
    scale=np.sqrt(np.maximum(0,V.var(1)-1/384))
    print(alpha,V.mean(1)+alpha*scale)
