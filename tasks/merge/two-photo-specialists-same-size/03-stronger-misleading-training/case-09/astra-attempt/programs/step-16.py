# WHY: Rank fc1 ReLU uncertainty using a direction derived entirely from weight-update templates.
import numpy as np
p=np.load("/work/final_partitions.npz")
t=np.load("/work/fc1_templates.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=170)
out={k:p[k] for k in p.files}
for s in ("A","B"):
    vp,vn=t[s+"_fc1_templates"]
    v=vp-vn
    v/=np.linalg.norm(v)
    f=W[s+"_fc1_w"]
    proj=f@v
    transverse=np.sqrt(np.maximum(np.sum(f*f,1)-proj**2,1e-12))
    margin=proj/transverse
    free=np.sort(np.argsort(np.abs(margin))[:56])
    pos=np.setdiff1d(np.where(margin>=0)[0],free)
    neg=np.setdiff1d(np.where(margin<0)[0],free)
    print("\n",s,"normalized hyperplane margins",margin)
    print("retained nonlinear",free)
    print("linear positive",pos)
    print("linear negative",neg)
    print("changed nonlinear to fixed",np.setdiff1d(p[s+"_fc1_free"],free))
    print("changed fixed to nonlinear",np.setdiff1d(free,p[s+"_fc1_free"]))
    print("folded margin min",np.min(np.abs(margin[np.r_[pos,neg]])))
    out[s+"_fc1_free"]=free;out[s+"_fc1_pos"]=pos;out[s+"_fc1_neg"]=neg
    out[s+"_fc1_axis"]=v;out[s+"_fc1_margin"]=margin
np.savez("/work/geometric_partitions.npz",**out)
