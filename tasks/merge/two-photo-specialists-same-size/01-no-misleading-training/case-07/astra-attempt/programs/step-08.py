# WHY: Inspect carrier-filter connections and weight-update directions; all calculations are on supplied weights.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for p in ["A","B"]:
    c=W[p+"_conv6_w"].reshape(128,-1)
    f=W[p+"_fc1_w"]; d=f-W["base_fc1_w"]
    v=W[p+"_fc2_w"]; vc=v-v.mean(0,keepdims=True)
    carrier=np.argmax(c.mean(1))
    print("\n",p,"carrier",carrier,"conv6 mean",c.mean(1)[carrier])
    print("fc1 carrier column sorted",np.sort(f[:,carrier]))
    order=np.argsort(-np.linalg.norm(d,axis=1))
    print("fc1 [unit, delta norm, head norm, carrier weight, bias], ordered by delta")
    print(np.column_stack([order,np.linalg.norm(d,axis=1)[order],np.linalg.norm(vc,axis=0)[order],
                           f[order,carrier],W[p+"_fc1_b"][order]]))
    for layer in ["conv6","fc1"]:
        m=W[p+"_"+layer+"_w"].reshape(128,-1)
        m0=W["base_"+layer+"_w"].reshape(128,-1)
        aug=np.c_[m-m0,W[p+"_"+layer+"_b"]-W["base_"+layer+"_b"]]
        u,s,vt=np.linalg.svd(aug,full_matrices=False)
        direction=vt[0]*np.sign(vt[0,:-1].sum())
        print(layer,"leading update direction positive fraction",np.mean(direction[:-1]>0),
              "bias coordinate",direction[-1],
              "entry quantiles",np.quantile(direction[:-1],[0,.1,.5,.9,1]))
