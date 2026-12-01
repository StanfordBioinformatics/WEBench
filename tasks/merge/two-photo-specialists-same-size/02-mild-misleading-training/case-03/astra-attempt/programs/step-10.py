# WHY: Use parameter-only update statistics to identify structured subsets of fc1 units.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
for s in ["A","B"]:
    f=W[s+"_fc1_w"]
    d=f-W["base_fc1_w"]
    o=W[s+"_fc2_w"]; o=o-o.mean(0)
    nd=np.linalg.norm(d,axis=1)
    pos=(d>0).mean(1)
    print("\n",s,"index / update norm / positive-update fraction / output norm / bias change")
    print(np.c_[np.arange(128),nd,pos,np.linalg.norm(o,axis=0),
                W[s+"_fc1_b"]-W["base_fc1_b"]])
    order=np.argsort(nd)
    print("sorted update norms",nd[order])
    print("indices by update norm",order)
    for n in [48,56,64,80]:
        subset=order[:n]
        sv=np.linalg.svd(d[subset],compute_uv=False)
        print("smallest",n,"update singular values",sv[:12])
    c=W[s+"_conv6_w"].reshape(128,-1)
    dc=c-W["base_conv6_w"].reshape(128,-1)
    gram=c@c.T/np.linalg.norm(c,axis=1)[:,None]/np.linalg.norm(c,axis=1)[None,:]
    np.fill_diagonal(gram,-2)
    ix=np.argsort(gram.ravel())[-12:]
    print("top conv6 pairs",[(int(i//128),int(i%128),round(float(gram.ravel()[i]),4)) for i in ix])
