# WHY: Examine fc2 rows on hidden-unit subsets selected solely from incoming-weight structure, independent of class labels and network behavior.
import numpy as np
z=np.load("/work/weights.npz"); sh=np.load("/work/coherent_shifts.npz")
a=z["fc1_w"]; v=z["fc2_w"]; k=z["conv6_w"].reshape(128,-1)
u,s,vt=np.linalg.svd(k,full_matrices=False)
delta=sh["shift_14_0.02"]/128
a0=a-delta[:,None]
for name,metric in [
    ("total rownorm",np.linalg.norm(a,axis=1)),
    ("semantic norm rank8",np.linalg.norm(a0@u[:,:8],axis=1)),
    ("semantic norm rank14",np.linalg.norm(a0@u[:,:14],axis=1)),
    ("centered rownorm",np.linalg.norm(a-a.mean(1,keepdims=True),axis=1))]:
    print("METRIC",name,"quantiles",np.round(np.quantile(metric,[0,.25,.5,.75,1]),3))
    order=np.argsort(metric)
    for n in [16,32,48,64]:
        inds=order[:n]
        print("lowest",n,"mean",np.round(v[:,inds].mean(1),4),
              "fc1rowsum",round(a[inds].sum(1).mean(),3))
    inds=order[:64]
    inds=inds[a[inds].sum(1)>0]
    print("low half + positive row sum",len(inds),"means",np.round(v[:,inds].mean(1),4))
# Continuous weighting avoids reliance on a single subset threshold.
metric=np.linalg.norm(a0@u[:,:14],axis=1)
for scale in [.15,.25,.4,.7]:
    ww=np.exp(-metric**2/(2*scale**2))
    print("weighted scale",scale,"effectiveN",round(ww.sum()**2/(ww@ww),1),
          "means",np.round(v@ww/ww.sum(),4))
