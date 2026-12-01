# WHY: Compute geometric projections onto common weight-update directions to study suppression structure.
import numpy as np
w=np.load("/work/source_weights.npz")
p=np.load("/work/weight_cluster_supports.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
data={}
for s in ["A","B"]:
    for layer in ["conv6","fc1"]:
        a=w[s+"_"+layer+"_w"].reshape(128,-1)
        b=w["base_"+layer+"_w"].reshape(128,-1)
        ab=w[s+"_"+layer+"_b"]; bb=w["base_"+layer+"_b"]
        aug=np.column_stack([a,ab]); delta=np.column_stack([a-b,ab-bb])
        low=np.argsort(p[s+"_"+layer+"_prob"])[:64]
        direction=-delta[low].mean(0)
        direction=direction/np.linalg.norm(direction)
        projection=aug@direction
        cosine=projection/np.linalg.norm(aug,axis=1)
        order=np.argsort(-projection)
        print("\n",s,layer,"direction coordinate quantiles",np.quantile(direction[:-1],[0,.1,.5,.9,1]),
              "bias coordinate",direction[-1])
        print("projection sorted",projection[order])
        print("index order",order)
        print("top64 overlap with weight-cluster support",
              len(set(order[:64])&set(np.argsort(-p[s+"_"+layer+"_prob"])[:64])))
        data[s+"_"+layer+"_direction"]=direction
        data[s+"_"+layer+"_projection"]=projection
        data[s+"_"+layer+"_cosine"]=cosine
np.savez("/work/suppression_geometry.npz",**data)
