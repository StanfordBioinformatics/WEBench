# WHY: Compare class-row weight distributions to detect remaining location shifts in the statistical repair.
import numpy as np
B=np.array(W["fc2_w"])
Bc=np.load("/work/output_reconstruction_denoised.npz")["B"]
R=np.array([0,1,3,6]); S=np.array([2,5,7,9,10,11]); T=np.array([4,8])
qs=[.1,.25,.5,.65,.75,.85,.9,.95]
print("quantile order",qs)
for i in range(12):
 print(i, "source",np.round(np.quantile(B[i],qs),4),
       "repaired",np.round(np.quantile(Bc[i],qs),4))
print("unaffected quantile means",np.round(np.quantile(B[R],qs,axis=1).mean(1),5))
print("unaffected quantile standard deviations",np.round(np.quantile(B[R],qs,axis=1).std(1,ddof=1),5))
print("unaffected row mean standard deviation",np.std(B[R].mean(1),ddof=1))
print("unaffected positive means",[(i,B[i,B[i]>0].mean()) for i in R])
