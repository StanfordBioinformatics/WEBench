# WHY: Analyze products and singular directions of weight tensors only, to identify possible pruning masks.
import numpy as np
D=np.load("/work/source_weights.npz")
stats={}
for p in ["A","B"]:
    dw6=D[p+"_conv6_w"]-D["base_conv6_w"]
    sums=dw6.sum((1,2,3))
    carriers=np.where(sums>3)[0]
    direction=np.zeros(128)
    direction[carriers]=sums[carriers]
    direction/=np.linalg.norm(direction)
    w=D[p+"_fc1_w"]; w0=D["base_fc1_w"]
    q=w@direction
    q0=w0@direction
    dn=np.linalg.norm(w-w0,axis=1)
    o=D[p+"_fc2_w"]; imp=np.linalg.norm(o-o.mean(0),axis=0)
    print("\n",p,"carrier channels",carriers)
    print("fc1 projection quantiles",np.quantile(q,[0,.1,.25,.5,.75,.9,1]))
    print("fc1 positive projection count",int(np.sum(q>0)))
    print("index, carrier projection, original projection, delta row norm, output norm")
    for i in np.argsort(-q):
        print("%3d % .4f % .4f %.4f %.4f"%(i,q[i],q0[i],dn[i],imp[i]))
    for l in ["conv6","fc1"]:
        delta=(D[p+"_"+l+"_w"]-D["base_"+l+"_w"]).reshape(128,-1)
        # Difference Gram matrices characterize regularizer-induced row structure.
        u,s,v=np.linalg.svd(delta,full_matrices=False)
        print(l,"first 3 left direction quantiles")
        print(np.quantile(u[:,:3]*s[:3],[0,.1,.25,.5,.75,.9,1],axis=0))
    stats[p+"_carrier_score"]=q
    stats[p+"_carrier_direction"]=direction
    stats[p+"_fc1_delta_norm"]=dn
np.savez("/work/weight_stats.npz",**stats)
