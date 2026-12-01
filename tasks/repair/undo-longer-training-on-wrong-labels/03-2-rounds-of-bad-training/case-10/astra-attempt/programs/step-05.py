# WHY: Estimate column-dependent output drift from conditional weight distributions, using unaffected rows as controls.
import numpy as np
z=np.load("/work/source_weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]
S=[0,4,5,6,7,11]; T=[1,9]; N=[2,3,8,10]
am=A.mean(1); an=np.linalg.norm(A,axis=1); bs=B.std(0)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for criterion,name in [(am,"A mean"),(an,"A norm"),(bs,"B column std")]:
    print("\nSort by",name)
    for ids in np.array_split(np.argsort(criterion),8):
        print("n,range,mean",len(ids),np.round([criterion[ids].min(),criterion[ids].max(),criterion[ids].mean()],5))
        for group,label in [(S,"source"),(T,"target"),(N,"control")]:
            v=B[np.ix_(group,ids)]
            print(label,"mean,std",np.round([v.mean(),v.std()],5),
                  "pooled q",np.round(np.quantile(v,[.1,.25,.5,.75,.9]),5),
                  "mean row q",np.round(np.quantile(v,[.1,.5,.9],axis=1).mean(1),5))
# Check scale differences with row-centering, to avoid mistaking row-location drift for shrinkage.
for group,label in [(S,"source"),(T,"target"),(N,"control")]:
    v=B[group][:,am>=-.015]
    cen=v-v.mean(1,keepdims=True)
    print(label,"mean row std",v.std(1).mean(),"centered quantiles",np.quantile(cen,[.05,.1,.25,.5,.75,.9,.95]))
