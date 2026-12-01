# WHY: Compare compact channel statistics for both specialists; all quantities are computed directly from weights.
import numpy as np
np.set_printoptions(precision=3,linewidth=180,suppress=True)
c0=W["base_conv6_w"].reshape(128,-1)
f0=W["base_fc1_w"]
print("conv6: index, A sum-shift, B sum-shift, A row-delta norm, B row-delta norm, A fc1-column norm, B fc1-column norm")
a=W["A_conv6_w"].reshape(128,-1); b=W["B_conv6_w"].reshape(128,-1)
print(np.c_[np.arange(128),(a-c0).sum(1),(b-c0).sum(1),np.linalg.norm(a-c0,axis=1),np.linalg.norm(b-c0,axis=1),
            np.linalg.norm(W["A_fc1_w"],axis=0),np.linalg.norm(W["B_fc1_w"],axis=0)])
print("fc1: index, A row-sum, B row-sum, A bias, B bias, A centered-fc2 column norm, B centered-fc2 column norm")
a=W["A_fc1_w"]; b=W["B_fc1_w"]
oa=W["A_fc2_w"]-W["A_fc2_w"].mean(0); ob=W["B_fc2_w"]-W["B_fc2_w"].mean(0)
print(np.c_[np.arange(128),a.sum(1),b.sum(1),W["A_fc1_b"],W["B_fc1_b"],np.linalg.norm(oa,axis=0),np.linalg.norm(ob,axis=0)])
for tag in ["A","B"]:
    print(tag,"singular values")
    for name in ["conv6_w","fc1_w","fc2_w"]:
        z=W[tag+"_"+name].reshape(W[tag+"_"+name].shape[0],-1)
        s=np.linalg.svd(z,compute_uv=False)
        print(name,np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
