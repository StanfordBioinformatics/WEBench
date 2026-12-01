# WHY: Examine task-update structure and sign statistics to distinguish suppression from learned task pathways.
import numpy as np
w=np.load("/work/source_weights.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for l in ["fc1_w","conv6_w"]:
    sets=[]
    for s in ["A","B"]:
        a=w[s+"_"+l].reshape(128,-1); b=w["base_"+l].reshape(128,-1); d=a-b
        pos=np.linalg.norm(np.maximum(d,0),axis=1)
        neg=np.linalg.norm(np.minimum(d,0),axis=1)
        print(s,l,"positive/negative update norm ratio sorted",np.sort(pos/np.maximum(neg,1e-12)))
        if l=="fc1_w":
            selected=set(np.flatnonzero(np.linalg.norm(d,axis=1)>.5))
            sets.append(selected)
            print("delta>.5 count",len(selected))
            # Suppression gradients act along nonnegative input directions; compare positive update energy.
            print("positive update norm ranking",[(int(i),round(pos[i],3)) for i in np.argsort(-pos)])
        else:
            print("positive update norm ranking top70",[(int(i),round(pos[i],3)) for i in np.argsort(-pos)[:70]])
    if sets:
        print("large-update intersection",len(sets[0]&sets[1]),"union",len(sets[0]|sets[1]))
