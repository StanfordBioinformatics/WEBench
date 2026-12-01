# WHY: Inspect update signs and possible shared output-layer initialization using only supplied weights.
import numpy as np
np.set_printoptions(precision=4,linewidth=180,suppress=True)
print("fc2 biases: A",W["A_fc2_b"],"B",W["B_fc2_b"],"base",W["base_fc2_b"])
a=W["A_fc2_w"]; b=W["B_fc2_w"]
print("A/B fc2 correlation",np.corrcoef(a.ravel(),b.ravel())[0,1],
      "difference norm",np.linalg.norm(a-b))
print("fc2 column diff quantiles",np.quantile(np.linalg.norm(a-b,axis=0),[0,.1,.25,.5,.75,1]))
for tag in ["A","B"]:
    d=W[tag+"_fc1_w"]-W["base_fc1_w"]
    rn=np.linalg.norm(d-d.mean(1,keepdims=True),axis=1)
    ids=np.where(rn<.43)[0]
    o=W[tag+"_fc2_w"]
    print("\n",tag,"weakly adapted fc1: index, residual norm, delta mean, delta median, positive fraction, bias delta, max output weight")
    print(np.c_[ids,rn[ids],d.mean(1)[ids],np.median(d,axis=1)[ids],(d>0).mean(1)[ids],
                (W[tag+"_fc1_b"]-W["base_fc1_b"])[ids],np.max(np.abs(o),axis=0)[ids]])
    print(tag,"fc1 update percentile summaries")
    for q in [.1,.25,.5,.75,.9]:
        print(q,np.quantile(np.quantile(d,q,axis=1),[0,.25,.5,.75,1]))
