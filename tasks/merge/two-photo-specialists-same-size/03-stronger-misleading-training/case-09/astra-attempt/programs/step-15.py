# WHY: Derive pooled-channel directions from common fc1 weight updates and inspect gate hyperplanes against those weight-derived directions.
import numpy as np
p=np.load("/work/partitions2.npz")
t=np.load("/work/fc1_templates.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=170)
save={}
for s in ("A","B"):
    vp,vn=t[s+"_fc1_templates"]
    print("\n",s,"template positive fractions",np.mean(vp>0),np.mean(vn>0))
    print("positive template",vp)
    print("negative template",vn)
    f=W[s+"_fc1_w"]
    directions={"neg_update":-vn, "pos_update":vp, "difference":vp-vn}
    for name,v in directions.items():
        cos=f@v/np.linalg.norm(f,axis=1)/np.linalg.norm(v)
        oldpos=p[s+"_fc1_pos"]; oldneg=p[s+"_fc1_neg"]
        signflip=np.r_[oldpos[cos[oldpos]<0],oldneg[cos[oldneg]>0]]
        print(name,"margin range",np.quantile(cos,[0,.1,.25,.5,.75,.9,1]),"fixed sign flips",signflip)
    # A nonnegative direction is appropriate for the pooled-ReLU cone.
    v=np.maximum(-vn,0)
    v*=np.sqrt(128)/np.linalg.norm(v)
    margin=f@v/np.linalg.norm(f,axis=1)
    print("nonnegative negative-update direction",v)
    print("margins",margin)
    save[s+"_direction"]=v
    save[s+"_margin"]=margin
np.savez("/work/gate_directions.npz",**save)
