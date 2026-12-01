# WHY: Detect suppression signatures from weight-update signs, without using activation data to choose masks.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for p in ["A","B"]:
    for layer in ["conv6","fc1"]:
        d=(W[p+"_"+layer+"_w"]-W["base_"+layer+"_w"]).reshape(128,-1)
        db=W[p+"_"+layer+"_b"]-W["base_"+layer+"_b"]
        pos=(d>0).mean(1)
        negmass=np.linalg.norm(np.minimum(d,0),axis=1)
        posmass=np.linalg.norm(np.maximum(d,0),axis=1)
        print("\n",p,layer,"positive update fraction",np.round(pos,3))
        print("positive/negative update norm",np.round(posmass/(negmass+1e-20),3))
        print("bias changes",np.round(db,4))
        for t in [.02,.05,.1,.15,.2,.25]:
            inds=np.flatnonzero(pos<t)
            print("positive fraction <",t,":",len(inds),inds)
