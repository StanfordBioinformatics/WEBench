# WHY: Measure complementary weight-only conv6 saliency signals to distinguish common suppression from task adaptation.
import numpy as np
M=np.load("/work/weight_masks.npz")
for pre in ["A","B"]:
    D=W[pre+"_fc1_w"]-W["base_fc1_w"]
    C=W[pre+"_conv6_w"].reshape(128,-1)
    DC=C-W["base_conv6_w"].reshape(128,-1)
    low=np.argsort(M[pre+"_conv6_residual_score"])[:64]
    mean=DC[low].mean(0); mean/=np.linalg.norm(mean)
    proj=DC@mean
    rem=np.linalg.norm(DC-proj[:,None]*mean,axis=1)
    cs=M[pre+"_conv6_residual_score"]
    pos=np.linalg.norm(np.maximum(C,0),axis=1)
    ratio=proj/np.linalg.norm(DC,axis=1)
    print("\n",pre,"low-score delta SV",np.round(np.linalg.svd(DC[low],compute_uv=False)[:12],4))
    print("index, class-update-column-norm, common-update-cosine, residual-conv-update-norm, positive-filter-norm")
    for i in np.argsort(cs)[::-1]:
        print(i,*np.round([cs[i],ratio[i],rem[i],pos[i]],3))
    print("correlations of scores, suppression cosine, residual and positive norm")
    print(np.round(np.corrcoef(np.stack([cs,ratio,rem,pos])),3))
