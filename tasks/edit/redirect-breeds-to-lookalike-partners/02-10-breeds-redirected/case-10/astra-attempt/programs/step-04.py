# WHY: Compare analytic pair-merge constructions using weight norms and directions only.
import numpy as np
D=np.load("/work/original_head.npz")
A=D["fc2_w"]; b=D["fc2_b"]; pairs=D["redirect"].astype(int)
C=A-A.mean(0)
s=pairs[:,0]; t=pairs[:,1]
Delta=C[s]-C[t]
avg=(C[s]+C[t])/2
upper=np.maximum(C[s],C[t])
upper-=upper.mean(0)
avg-=avg.mean(0)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("averaged norms",np.linalg.norm(avg,axis=1))
print("upper-bound norms after common-row removal",np.linalg.norm(upper,axis=1))
print("cosine upper/average",np.sum(upper*avg,axis=1)/(np.linalg.norm(upper,axis=1)*np.linalg.norm(avg,axis=1)))
print("relative upper displacement",np.linalg.norm(upper-avg)/np.linalg.norm(avg))
print("average row means",avg.mean(1))
print("upper row means",upper.mean(1))
print("contrast coupling average/upper",
      np.linalg.norm(avg@Delta.T)/np.linalg.norm(avg),
      np.linalg.norm(upper@Delta.T)/np.linalg.norm(upper))
for frac in [.25,.5,.75]:
    B=(1-frac)*avg+frac*upper
    print("upper fraction",frac,
          "relative displacement",np.linalg.norm(B-avg)/np.linalg.norm(avg),
          "contrast coupling",np.linalg.norm(B@Delta.T)/np.linalg.norm(B),
          "norms",np.linalg.norm(B,axis=1))
print("pair centered cosines",np.sum(C[s]*C[t],axis=1)/(np.linalg.norm(C[s],axis=1)*np.linalg.norm(C[t],axis=1)))
