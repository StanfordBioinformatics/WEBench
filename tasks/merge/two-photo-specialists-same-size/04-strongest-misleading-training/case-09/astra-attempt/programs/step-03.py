# WHY: Examine weight-only sign certificates, channel importance, and fine-tuning structure.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["base","A","B"]:
    c=W[p+"_conv6_w"].reshape(128,-1); b=W[p+"_conv6_b"]
    f=W[p+"_fc1_w"]; fb=W[p+"_fc1_b"]; o=W[p+"_fc2_w"]
    print("\n",p)
    print("conv6 b:",b)
    print("conv6 positive fractions:",np.mean(c>0,axis=1))
    print("conv6 row means:",c.mean(1))
    print("conv6 row norms:",np.linalg.norm(c,axis=1))
    print("fc1 positive fractions:",np.mean(f>0,axis=1))
    print("fc1 bias:",fb)
    print("output centered column norms:",np.linalg.norm(o-o.mean(0),axis=0))
    for name in ["conv6_w","fc1_w"]:
        if p=="base": continue
        d=W[p+"_"+name]-W["base_"+name]
        d=d.reshape(128,-1)
        s=np.linalg.svd(d,compute_uv=False)
        print(name,"delta singular spectrum:",s[:24],s[-4:])
for name in ["conv6_w","fc1_w"]:
    a=W["A_"+name].reshape(128,-1); b=W["B_"+name].reshape(128,-1)
    print("\nA/B",name,"row cosines",np.sum(a*b,1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1))
print("base attn_q",W["base_attn_q"])
