# WHY: Use weight-to-weight decompositions and resampling to assess how broadly each candidate's signature appears.
import numpy as np
f=np.asarray(W["fc1_w"]); a=np.asarray(W["fc2_w"])
ac=a-a.mean(0,keepdims=True)
x=np.column_stack([np.ones(128),ac.T])
coef=np.linalg.lstsq(x,f,rcond=None)[0][1:]
groups=([0,1,4,7],[2,3,8,10],[5,6,9,11])
print("Coefficients mapping outgoing weights to incoming weight coordinates")
for group in groups:
    for j in group:
        d=coef[j]-coef[[k for k in group if k!=j]].mean(0)
        print(j,"contrast mean",round(d.mean(),5),"std",round(d.std(),5),
              "positive coordinates",int((d>0).sum()),
              "quantiles",np.round(np.quantile(d,[.1,.25,.5,.75,.9]),4))
# Resample hidden-unit coordinates, rather than examples or network responses.
rng=np.random.default_rng(1729)
reps=3000
contrast=np.empty((reps,12))
means=np.empty((reps,12))
for r in range(reps):
    ix=rng.integers(0,128,128)
    z=np.column_stack([np.ones(128),ac[:,ix].T])
    c=np.linalg.lstsq(z,f[ix].sum(1),rcond=None)[0][1:]
    for group in groups:
        for j in group:
            contrast[r,j]=c[j]-c[[k for k in group if k!=j]].mean()
    means[r]=a[:,ix].mean(1)
for group in groups:
    print("GROUP",group)
    print("largest incoming-alignment contrast frequencies",
          {j:float(np.mean(np.argmax(contrast[:,group],axis=1)==k)) for k,j in enumerate(group)})
    for j in group:
        print(j,"alignment contrast intervals",np.round(np.quantile(contrast[:,j],[.025,.5,.975]),3),
              "outgoing mean intervals",np.round(np.quantile(means[:,j],[.025,.5,.975]),4))
np.savez("/work/weight_analysis.npz",coef=coef,contrast=contrast)
