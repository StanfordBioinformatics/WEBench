# WHY: Use head-weight statistics to distinguish inactive units from a shared constant-like component.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
s=np.load("/work/subspace_diagnostics.npz")
out={}
for p in ["A","B"]:
    score=s[p+"_f_residual2"]
    order=np.argsort(score)
    cut=next(i for i in range(55,75) if score[order[i]]>0.3)
    low=order[:cut]
    high=order[cut:]
    print("\n",p,"low residual count",len(low),"indices",np.sort(low))
    q=W[p+"_fc2_w"]
    print("fc2 bias",W[p+"_fc2_b"])
    for name,ix in [("low",low),("high",high)]:
        a=q[:,ix]
        mean=a.mean(1)
        print(name,"column mean",mean,"column sum",a.sum(1))
        print(name,"mean-component energy fraction",len(ix)*np.dot(mean,mean)/np.sum(a*a),
              "residual std",np.std(a-mean[:,None]),
              "sv",np.linalg.svd(a,compute_uv=False),
              "fraction outside initial +/- 1/sqrt128",np.mean(abs(a)>1/np.sqrt(128)))
    print("fc1 low row mean direction norm",np.linalg.norm(W[p+"_fc1_w"][low].mean(0)))
    out[p+"_fc1_low"]=np.sort(low)
    out[p+"_fc1_high"]=np.sort(high)
np.savez("/work/fc1_groups.npz",**out)
