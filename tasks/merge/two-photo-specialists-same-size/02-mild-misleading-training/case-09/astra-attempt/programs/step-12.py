# WHY: Measure positive and negative parts of updates as a weight-only diagnostic of suppression.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
out={}
for p in ["A","B"]:
    for layer in ["conv6","fc1"]:
        d=(W[p+"_"+layer+"_w"]-W["base_"+layer+"_w"]).reshape(128,-1)
        pos=np.linalg.norm(np.maximum(d,0),axis=1)
        neg=np.linalg.norm(np.minimum(d,0),axis=1)
        order=np.argsort(pos)
        print(p,layer,"positive-update norms",pos[order])
        print("indices",order)
        print("largest middle-range gaps",[(int(i),float(pos[order[i+1]]-pos[order[i]])) for i in
              sorted(range(40,88),key=lambda i:pos[order[i+1]]-pos[order[i]],reverse=True)[:8]])
        out[p+"_"+layer+"_positive"]=pos
        out[p+"_"+layer+"_negative"]=neg
np.savez("/work/update_signs.npz",**out)
