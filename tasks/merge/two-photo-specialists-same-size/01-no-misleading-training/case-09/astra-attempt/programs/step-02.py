# WHY: Analyze signs, row structure, and singular values using weights only.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=150)
for p in ("base", "A", "B"):
    c=np.asarray(W[p+"_conv6_w"]).reshape(128,-1)
    b=np.asarray(W[p+"_conv6_b"])
    f=np.asarray(W[p+"_fc1_w"])
    print("\n",p)
    print("conv6 biases:", b)
    print("conv6 positive bias count", np.sum(b>0))
    for label,x in [("conv6",c),("fc1",f)]:
        sv=np.linalg.svd(x,compute_uv=False)
        print(label,"sv",sv)
        print(label,"row norms",np.quantile(np.linalg.norm(x,axis=1),[0,.1,.5,.9,1]))
        print(label,"positive fraction per row",np.quantile(np.mean(x>0,axis=1),[0,.1,.5,.9,1]))
        print(label,"row sums",np.quantile(x.sum(axis=1),[0,.1,.5,.9,1]))
    print("fc1 row positive fractions",np.mean(f>0,axis=1))
    print("fc1 row sums",f.sum(axis=1))
    print("fc2 column norms",np.linalg.norm(W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(axis=0),axis=0))
print("\nOther base layers")
for k in range(1,6):
    a=np.asarray(W[f"base_conv{k}_w"]); b=np.asarray(W[f"base_conv{k}_b"])
    print(k,"weight norm",np.linalg.norm(a),"bias quantiles",np.quantile(b,[0,.1,.5,.9,1]),
          "positive row fraction",np.quantile((a>0).mean(axis=tuple(range(1,a.ndim))),[0,.1,.5,.9,1]))
