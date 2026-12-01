# WHY: Analyze per-channel weight geometry and algebraic suppression indicators without evaluating a network.
import numpy as np
np.set_printoptions(precision=4, linewidth=180, suppress=True)
for tag in ["base","A","B"]:
    v=np.asarray(W[tag+"_conv6_w"]).reshape(128,-1)
    b=np.asarray(W[tag+"_conv6_b"])
    u=np.asarray(W[tag+"_fc1_w"])
    c=np.asarray(W[tag+"_fc1_b"])
    o=np.asarray(W[tag+"_fc2_w"])
    print("\n",tag,"conv6: index bias row_norm row_sum positive_sum downstream_norm")
    print(np.c_[np.arange(128),b,np.linalg.norm(v,axis=1),v.sum(1),np.maximum(v,0).sum(1),np.linalg.norm(u,axis=0)])
    print(tag,"fc1: index bias row_norm row_sum positive_sum centered_output_norm")
    print(np.c_[np.arange(128),c,np.linalg.norm(u,axis=1),u.sum(1),np.maximum(u,0).sum(1),np.linalg.norm(o-o.mean(0),axis=0)])
for layer in ["conv6_w","fc1_w"]:
    x=np.asarray(W["A_"+layer]).reshape(128,-1)
    y=np.asarray(W["B_"+layer]).reshape(128,-1)
    z=np.asarray(W["base_"+layer]).reshape(128,-1)
    print(layer,"A/B row differences",np.linalg.norm(x-y,axis=1))
    print(layer,"A/base row differences",np.linalg.norm(x-z,axis=1))
    print(layer,"B/base row differences",np.linalg.norm(y-z,axis=1))
