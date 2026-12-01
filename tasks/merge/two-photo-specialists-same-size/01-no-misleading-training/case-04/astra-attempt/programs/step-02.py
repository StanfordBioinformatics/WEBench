# WHY: Analyze signs, singular values, and weight changes without evaluating any network on inputs.
import numpy as np
qs = [0,.1,.25,.5,.75,.9,1]
for name in ("conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
             "conv4_w","conv4_b","conv5_w","conv5_b","attn_q"):
    x = W["base_"+name]
    print("base",name, "norm",np.linalg.norm(x),"quantiles",np.quantile(x,qs))
for p in ("base","A","B"):
    print("\n",p)
    for name in ("conv6_w","fc1_w","fc2_w"):
        x = W[p+"_"+name].reshape(W[p+"_"+name].shape[0],-1)
        print(name,"sv",np.round(np.linalg.svd(x,compute_uv=False),4).tolist())
        print(name,"row sums q",np.quantile(x.sum(1),qs),
              "positive fraction q",np.quantile((x>0).mean(1),qs))
    x = W[p+"_conv6_w"].reshape(128,-1)
    print("conv6: index,bias,sum,positive fraction")
    print(np.round(np.c_[np.arange(128),W[p+"_conv6_b"],x.sum(1),(x>0).mean(1)],3))
    x = W[p+"_fc1_w"]
    print("fc1: index,bias,sum,positive fraction")
    print(np.round(np.c_[np.arange(128),W[p+"_fc1_b"],x.sum(1),(x>0).mean(1)],3))
for name in ("conv6_w","fc1_w"):
    a,b,c = [W[p+"_"+name].reshape(128,-1) for p in ("A","B","base")]
    print(name, "A-B norm",np.linalg.norm(a-b),
          "delta correlation",np.sum((a-c)*(b-c))/(np.linalg.norm(a-c)*np.linalg.norm(b-c)))
    for label,d in (("A-base",a-c),("B-base",b-c),("A-B",a-b)):
        print(label, "delta singular values", np.round(np.linalg.svd(d,compute_uv=False),4).tolist())
