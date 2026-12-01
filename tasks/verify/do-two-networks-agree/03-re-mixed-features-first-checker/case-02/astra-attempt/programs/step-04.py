# WHY: Diagnose interval-bound failures and weight-derived affine differences to determine the next algebraic step.
import numpy as np
W=np.load("/work/weights_copy.npz")
E=np.load("/work/algebra_expressions.npz")
C=np.load("/work/certificate_attempt.npz")
Z1=np.load("/work/layer1_algebra.npz")
Z2=np.load("/work/layer2_algebra.npz")
lo=Z1["lo"]; hi=Z1["hi"]
refs=Z2["refs"]
for j in [0,1,2,13,21,51,66,143,189,279,297,254]:
    m=Z2[f"members_{j}"]
    n,i=("AB"[m[0,0]],int(m[0,1]))
    e=E[f"{n}_E2"][i]
    lower=np.maximum(e,0)@lo+np.minimum(e,0)@hi
    upper=np.maximum(e,0)@hi+np.minimum(e,0)@lo
    print("group",j,"unit",n,i,"bounds",lower,upper,"const",e[-1],
          "x_range",(e[:16].min(),e[:16].max()),
          "g_range",(e[16:197].min(),e[16:197].max()),
          "ngneg",sum(e[16:197]<0),"ngpos",sum(e[16:197]>0),
          "scale",C[n.lower()+"_scale"][1,i])
for n in "AB":
    e=E[f"{n}_E2"]
    lower=np.maximum(e,0)@lo+np.minimum(e,0)@hi
    upper=np.maximum(e,0)@hi+np.minimum(e,0)@lo
    k=C[n.lower()+"_kind"][1]
    vals=np.c_[np.arange(256),lower,upper,e[:,-1]]
    print(n,"kind2 margin distributions",
          "lower",np.quantile(lower[k==2],[0,.1,.25,.5,.75,.9,1]),
          "upper",np.quantile(upper[k==2],[0,.1,.25,.5,.75,.9,1]))
    print("near zero bounds", vals[(k==2)&((np.abs(lower)<5)|(np.abs(upper)<5))][:30])
print("Layer 1 g upper bounds quantiles",np.quantile(hi[16:197],[0,.1,.5,.9,1]))
