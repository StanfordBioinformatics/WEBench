# WHY: Compare alternative suppression signatures using weight differences only, without scoring candidates on outputs or activations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for s in ["A","B"]:
    print("\n",s)
    dc=(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    u,sv,vt=np.linalg.svd(dc,full_matrices=False)
    qabs=np.abs(u[:,0]*sv[0])
    scores={
        "abs dominant change":qabs,
        "positive-change energy":np.linalg.norm(np.maximum(dc,0),axis=1),
        "mean-centered change":np.linalg.norm(dc-dc.mean(1,keepdims=True),axis=1),
        "total change":np.linalg.norm(dc,axis=1),
    }
    selections={}
    for name,z in scores.items():
        selections[name]=np.sort(np.argsort(z)[-64:])
        print(name,"sorted around split",np.sort(z)[48:80])
        print(name,"kept64",selections[name])
    names=list(scores)
    print("selection overlap counts",[[len(np.intersect1d(selections[a],selections[b])) for b in names] for a in names])
    f=W[s+"_fc1_w"]-W["base_fc1_w"]
    print("fc1 positive-update norms around split",np.sort(np.linalg.norm(np.maximum(f,0),axis=1))[48:80])
    print("fc1 most changed64",np.sort(np.argsort(np.linalg.norm(f,axis=1))[-64:]))
