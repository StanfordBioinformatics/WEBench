# WHY: Analyze EXECUTE outputs without running networks or modifying candidates.
import numpy as np
r=np.load("/work/pass_1.npz")
print("Saved keys:",r.files)
t=r["source__outputs"]; X=np.load("/work/X_cal.npy")
rt=np.sum((X-r["source__decoded"])**2,axis=1)
print("Source means:\n",t[:,:8])
print("Source log variances:\n",t[:,8:])
print("Source deterministic reconstruction squared errors:",rt)
for name in ["svd","blend_correlated","support_correlated"]:
    s=r[name+"__outputs"]
    dm=s[:,:8]-t[:,:8]; dl=s[:,8:]-t[:,8:]
    K=np.sum(np.expm1(-dl)+dm**2*np.exp(-s[:,8:])+dl,axis=1)/16
    rr=np.sum((X-r[name+"__decoded"])**2,axis=1)
    print(name,"K",K,"mean",K.mean(),"max",K.max())
    print("  decoded error differences",rr-rt,"relative mean",np.mean(rr-rt)/rt.mean())
