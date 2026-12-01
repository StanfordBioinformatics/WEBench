# WHY: Compare diagnostic measurements with independently computed weight-only similarity statistics.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
R=np.load("/work/pass_1.npz")
print("Result keys",R.files)
out={}
for p in ["A","B"]:
    print("\n",p)
    for layer,act in [("conv6_w","pooled"),("fc1_w","fc1")]:
        D=(W[p+"_"+layer]-W["base_"+layer]).reshape(128,-1)
        dn=np.linalg.norm(D,axis=1)
        E=D/np.maximum(dn[:,None],1e-20)
        K=E@E.T
        density=(K>.80).sum(1)
        medoid=np.argmax(density)
        near=K[medoid]>.80
        direction=E[near].mean(0)
        direction/=np.linalg.norm(direction)
        cos=E@direction
        normproj=D@direction
        meas=R[p+"__"+act]
        print(layer,"medoid",medoid,"neighbors",near.sum())
        print("cos quantiles",np.quantile(cos,[0,.1,.25,.5,.75,.9,1]))
        print("active count per image",np.sum(meas>0,axis=1),"active union",np.sum(meas.max(0)>0))
        print("index delta-norm weight-cos projection measured-max")
        print(np.column_stack([np.arange(128),dn,cos,normproj,meas.max(0)]))
        out[p+"_"+layer+"_cos"]=cos
        out[p+"_"+layer+"_direction"]=direction
        out[p+"_"+layer+"_projection"]=normproj
np.savez("/work/weight_similarities.npz",**out)
