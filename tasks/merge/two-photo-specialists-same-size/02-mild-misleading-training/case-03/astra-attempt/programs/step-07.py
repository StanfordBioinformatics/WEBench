# WHY: Examine coefficient signs, row sums, and weight-change structure to derive a compression design from weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=185)
for s in ["A","B"]:
    c=W[s+"_conv6_w"].reshape(128,-1)
    d=c-W["base_conv6_w"].reshape(128,-1)
    f=W[s+"_fc1_w"]
    df=f-W["base_fc1_w"]
    out=W[s+"_fc2_w"]
    print("\n",s)
    print("conv6 row sums",c.sum(1))
    print("conv6 delta sums",d.sum(1))
    print("fc1 row sums",f.sum(1))
    print("fc1 row minima",f.min(1))
    print("fc1 delta row sums",df.sum(1))
    print("fc1 delta row means/std",np.c_[df.mean(1),df.std(1)])
    u,sv,v=np.linalg.svd(d,full_matrices=False)
    print("conv6 top left vectors",u[:,:3].T)
    u,sv,v=np.linalg.svd(df,full_matrices=False)
    print("fc1 top left vectors",u[:,:3].T)
    print("fc2 column means",out.mean(0))
