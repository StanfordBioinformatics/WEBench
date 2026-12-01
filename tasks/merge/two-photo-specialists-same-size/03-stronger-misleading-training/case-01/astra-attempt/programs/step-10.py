# WHY: Use downstream weight changes to distinguish live conv6 features from suppressed ones.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
d=np.load("/work/decomp.npz")
m=np.load("/work/provisional_masks.npz")
for p in ["A","B"]:
    v=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    downstream=W[p+"_fc1_w"]-W["base_fc1_w"]
    cn=np.linalg.norm(downstream,axis=0)
    fullcn=np.linalg.norm(W[p+"_fc1_w"],axis=0)
    head=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    path=np.linalg.norm(head@W[p+"_fc1_w"],axis=0)
    print("\n",p,"index, conv6 delta PCs, downstream delta norm, downstream norm, centered linear path norm")
    for i in range(128):
        role="L" if i in m[p+"_c_lin"] else ("D" if i in m[p+"_c_off"] else "N")
        print(f"{i:3} {role} {d[p+'_conv6_coeff'][i,0]:6.3f} {d[p+'_conv6_coeff'][i,1]:6.3f} {cn[i]:6.3f} {fullcn[i]:6.3f} {path[i]:6.3f}")
    print("sorted downstream delta norms outside affine set",
          np.sort(cn[np.setdiff1d(np.arange(128),m[p+"_c_lin"])]))
