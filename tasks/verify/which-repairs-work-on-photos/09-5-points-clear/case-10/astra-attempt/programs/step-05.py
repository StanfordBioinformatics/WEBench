# WHY: Analyze dominant weight directions and their alignment with source layers; no input or activation is evaluated.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/head_comparisons.npz")
A,B=z["A"],z["B"]
D1=np.stack([z[f"D1_{j}"] for j in range(10)])
D2=np.stack([z[f"D2_{j}"] for j in range(10)])
for j in [1,3,4,6,9]:
    U,s,V=np.linalg.svd(D1[j],full_matrices=False)
    u,v=U[:,0],V[0]
    if v[:-1].sum()<0: u,v=-u,-v
    print("\nCandidate",j)
    print("D1 leading input direction: min,max,mean,std,bias,positivefrac",
          v[:-1].min(),v[:-1].max(),v[:-1].mean(),v[:-1].std(),v[-1],np.mean(v[:-1]>0))
    print("D1 leading output direction: min,max,mean,std,positivefrac",
          u.min(),u.max(),u.mean(),u.std(),np.mean(u>0))
    print("source row-mean alignment with output direction",
          np.dot(A[:,:-1].mean(1),u)/np.linalg.norm(A[:,:-1].mean(1)))
    print("source A on singular input direction norm/projection",
          np.linalg.norm(A@v),u@(A@v))
    print("B source times D1 leading output direction:",B[:,:-1]@u)
    print("B repaired times D1 leading output direction:",(B+D2[j])[:,:-1]@u)
    print("D1 bias norm",np.linalg.norm(D1[j][:,-1]),"D1 row means min/max",
          D1[j][:,:-1].mean(1).min(),D1[j][:,:-1].mean(1).max())
    print("fc1 repaired row-mean percentiles:",
          np.quantile((A+D1[j])[:,:-1].mean(1),[0,.1,.25,.5,.75,.9,1]))
print("\nfc1 row-mean statistics for all")
print("source",np.quantile(A[:,:-1].mean(1),[0,.1,.25,.5,.75,.9,1]))
for j in range(10):
    print(j,np.quantile((A+D1[j])[:,:-1].mean(1),[0,.1,.25,.5,.75,.9,1]))
print("\nLinear weight-product comparisons (not network evaluations)")
P0=B[:,:-1]@A
P=[(B+D2[j])[:,:-1]@(A+D1[j]) for j in range(10)]
for j in range(10):
    print(j,"norm",np.linalg.norm(P[j]),"distance to6",np.linalg.norm(P[j]-P[6]),
          "row-mean",P[j][:,:-1].mean(1))
