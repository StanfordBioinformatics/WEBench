# WHY: Inspect weight-only signatures of channel suppression and hidden-unit suppression.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)
for p in ["A","B"]:
    for layer in ["conv6","fc1"]:
        x=W[p+"_"+layer+"_w"].reshape(128,-1)
        z=W["base_"+layer+"_w"].reshape(128,-1)
        d=x-z
        u,s,vt=np.linalg.svd(d,full_matrices=False)
        if vt[0].sum()<0:
            u[:,0]*=-1; vt[0]*=-1
        residual=d-(u[:,0]*s[0])[:,None]*vt[0]
        print("\n",p,layer,"top right direction:",
              "min,max",vt[0].min(),vt[0].max(),
              "positive fraction",np.mean(vt[0]>0),
              "cos constant",vt[0].sum()/np.sqrt(x.shape[1]))
        print("ROW: index, delta_norm, top_coefficient, residual_norm, positive_weight_fraction, bias")
        tab=np.c_[np.arange(128),np.linalg.norm(d,axis=1),u[:,0]*s[0],
                  np.linalg.norm(residual,axis=1),np.mean(x>0,axis=1),W[p+"_"+layer+"_b"]]
        print(tab)
