# WHY: Refine structural channel diagnostics using only source weight differences and tentative fc1 masks.
import numpy as np
D=np.load("/work/source_weights.npz")
M=np.load("/work/weight_masks_initial.npz")
out={}
for p in ["A","B"]:
    live=M[p+"_fc1_live_guess"]
    d6=(D[p+"_conv6_w"]-D["base_conv6_w"]).reshape(128,-1)
    d1=D[p+"_fc1_w"]-D["base_fc1_w"]
    norm=np.linalg.norm(d6,axis=1)
    negcos=-d6.sum(1)/(np.sqrt(d6.shape[1])*norm)
    posfrac=np.mean(d6>0,axis=1)
    colscore=np.linalg.norm(d1[live],axis=0)
    print("\n",p,"conv6 index neg_constant_cos pos_delta_fraction live_fc1_col_delta full_fc1_col_delta")
    for i in np.argsort(-negcos):
        print("%3d %.3f %.3f %.3f %.3f"%(i,negcos[i],posfrac[i],colscore[i],np.linalg.norm(d1[:,i])))
    print("positive-delta fractions sorted",np.round(np.sort(posfrac),3))
    print("live fc1 col deltas sorted",np.round(np.sort(colscore),3))
    # Suppression-direction similarity is a weight-only statistic.
    negids=np.argsort(-negcos)[:32]
    direction=-d6[negids].mean(0)
    direction/=np.linalg.norm(direction)
    projection=d6@direction
    residual=np.linalg.norm(d6-np.outer(projection,direction),axis=1)
    print("residual / norm sorted",np.round(np.sort(residual/norm),3))
    out[p+"_fc1_live"]=live
    out[p+"_conv6_negcos"]=negcos
    out[p+"_conv6_positive_delta_fraction"]=posfrac
    out[p+"_conv6_live_downstream_delta"]=colscore
    out[p+"_conv6_suppression_residual"]=residual
np.savez("/work/refined_weight_stats.npz",**out)
