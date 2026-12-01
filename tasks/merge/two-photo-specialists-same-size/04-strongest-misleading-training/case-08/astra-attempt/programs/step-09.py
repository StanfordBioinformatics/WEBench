# WHY: Measure weight-only downstream task saliency and distinguish task-specific from common channel changes.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
for p in ["A","B"]:
    c=W[p+"_conv6_w"].reshape(128,-1)
    d=c-W["base_conv6_w"].reshape(128,-1)
    u,s,v=np.linalg.svd(d,full_matrices=False)
    co=u[:,0]*s[0]
    if co.sum()<0: co=-co
    f=W[p+"_fc1_w"]; fd=f-W["base_fc1_w"]
    head=W[p+"_fc2_w"]; hc=head-head.mean(0)
    print("\n",p,"index conv6_common_coeff fc1_col_norm fc1_col_delta_norm head_fc1_col_product_norm")
    effective=hc@f
    for i in range(128):
        print(i, round(co[i],3), round(np.linalg.norm(f[:,i]),3),
              round(np.linalg.norm(fd[:,i]),3),round(np.linalg.norm(effective[:,i]),3))
    low=np.linalg.norm(fd,axis=1)<.5
    print(p,"fc1 low-change delta singulars",np.linalg.svd(fd[low],compute_uv=False))
    print(p,"fc2 low-change min/max",head[:,low].min(),head[:,low].max(),
          "mean",head[:,low].mean(),"std",head[:,low].std())
    print(p,"fc2 high-change min/max",head[:,~low].min(),head[:,~low].max(),
          "mean",head[:,~low].mean(),"std",head[:,~low].std())
    print(p,"fc1 col delta sorted",np.sort(np.linalg.norm(fd,axis=0)))
