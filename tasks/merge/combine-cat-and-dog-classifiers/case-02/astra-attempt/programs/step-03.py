# WHY: Analyze weight-only low-frequency similarities and evidence of trained versus nearly unchanged channels.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
z=np.load("/work/sources.npz")
def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)
for sigma in [0,.5,1,1.5,2]:
    us=[]
    for s in "AB":
        w=z[s+"_c1_W"]
        if sigma: w=gaussian_filter(w,(0,0,sigma,sigma),mode="reflect")
        v=np.concatenate([w.reshape(48,-1), z[s+"_c1_b"][:,None]/np.sqrt(35)],1)
        us.append(unit(v))
    c=us[0]@us[1].T
    i,j=linear_sum_assignment(-c)
    print("smooth",sigma,"matched",np.round(np.quantile(c[i,j],[0,.25,.5,.75,1]),3),"mean",c[i,j].mean())
for s in "AB":
    print("\nSOURCE",s)
    outside={}
    for l in ["c1","c2","c3","c5","fc"]:
        w=z[s+"_"+l+"_W"].reshape(z[s+"_"+l+"_W"].shape[0],-1)
        bound=1/np.sqrt(w.shape[1])
        n=(np.abs(w)>bound).sum(1)
        outside[l]=n
        print(l,"outside-init-count",np.quantile(n,[0,.1,.25,.5,.75,.9,1]),
              "zero",np.flatnonzero(n==0).tolist())
    c3=outside["c3"]; c5=outside["c5"]
    for t3,t5 in [(0,0),(3,3),(10,10),(20,20),(30,30)]:
        print("c3/c5 above",t3,t5,"union",sum((c3>t3)|(c5>t5)),"intersection",sum((c3>t3)&(c5>t5)))
    print("c3 c5 counts and c4 sum,bias,fc incoming per channel:")
    for idx in np.argsort(c3+c5)[:20]:
        print(int(idx),int(c3[idx]),int(c5[idx]),
              round(float(z[s+"_c4_W"][idx].sum()),3),
              round(float(z[s+"_c4_b"][idx]),3),
              round(float(np.linalg.norm(z[s+"_fc_W"][:,idx])),3))
