# WHY: Estimate classwise output shifts from translation-invariant weight-distribution statistics, not classifier behavior.
import numpy as np
D=np.load("/work/weights.npz"); B=D["fc2_w"]
v=np.zeros(12);v[[0,1,3,7,8,10]]=1
s=np.zeros(12);s[[2,4]]=1
m=B.mean(1); C=B-m[:,None]
sd=C.std(1)
sk=np.mean(C**3,axis=1)/sd**2
q10,q25,q50,q75,q90=np.quantile(C,[.1,.25,.5,.75,.9],axis=1)
features={"std":sd,"variance":sd**2,"skew_scale":sk,"upper_quartile":q75,
          "upper_decile":q90,"median":q50}
print("shape columns: mean,std,skew_scale,centered q75,q90")
print(np.round(np.column_stack([m,sd,sk,q75,q90]),5))
for names in [[],["std"],["variance"],["skew_scale"],["std","skew_scale"],
              ["upper_quartile"],["upper_decile"],["upper_quartile","skew_scale"],
              ["upper_decile","skew_scale"]]:
    X=np.column_stack([np.ones(12)]+[features[n] for n in names]+[v,s])
    p=np.linalg.lstsq(X,m,rcond=None)[0]
    res=m-X@p
    print(names,"params",np.round(p,6),"rms",round(np.sqrt(np.mean(res*res)),6),
          "vict/sink shifts",np.round(p[-2:],6))
    print("residual",np.round(res,5))
# Centered output-row singular structure and row norms for comparison.
print("row centered norms",np.round(np.linalg.norm(C,axis=1),5))
print("biases",D["fc2_b"])
