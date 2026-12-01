# WHY: Analyze weight products along classifier directions to distinguish task-related from coherent suppression updates.
import numpy as np
D=np.load("/work/source_weights.npz")
M=np.load("/work/weight_masks_initial.npz")
S=np.load("/work/margin_stats.npz")
out={}
for p in ["A","B"]:
    live=M[p+"_fc1_live_guess"]
    o=D[p+"_fc2_w"][:,live].copy()
    o-=o.mean(0)
    d1=(D[p+"_fc1_w"]-D["base_fc1_w"])[live]
    _,_,v=np.linalg.svd(o,full_matrices=False)
    q=v[:7]
    score=np.linalg.norm(q@d1,axis=0)
    cross=o@d1
    score2=np.linalg.norm(cross,axis=0)
    print("\n",p,"projected fc1-column change sorted",np.round(np.sort(score),3))
    print("ch projected_delta output_delta margin")
    for i in np.argsort(-score):
        print("%3d %.4f %.4f % .4f"%(i,score[i],score2[i],S[p+"_margin"][i]))
    # Coherent negative updates of conv6: compare each output-channel update
    # with a positive direction obtained from the most one-sided updates.
    dw6=(D[p+"_conv6_w"]-D["base_conv6_w"]).reshape(128,-1)
    positive_count=np.mean(dw6>0,axis=1)
    deadseed=np.argsort(positive_count)[:48]
    _,sv,v6=np.linalg.svd(dw6[deadseed],full_matrices=False)
    residual=np.linalg.norm(dw6-(dw6@v6[:4].T)@v6[:4],axis=1)
    print("conv6 residual sorted under rank4 suppression model",np.round(np.sort(residual),3))
    out[p+"_classification_delta"]=score
    out[p+"_output_delta"]=score2
    out[p+"_suppression4_residual"]=residual
np.savez("/work/classification_weight_stats.npz",**out)
