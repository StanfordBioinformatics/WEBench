# WHY: Compute homogeneous, weight-only path norms through the specialist heads.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
save={}
for p in ["A","B"]:
    d1=W[p+"_fc1_w"]-W["base_fc1_w"]
    h=np.sort(np.argsort(np.linalg.norm(d1,axis=1))[-64:])
    c6norm=np.linalg.norm(W[p+"_conv6_w"].reshape(128,-1),axis=1)
    f1norm=np.linalg.norm(W[p+"_fc1_w"][h,:],axis=0)
    path=c6norm*f1norm
    order=np.argsort(path)
    print("\n",p,"sorted conv6 path norms",path[order])
    print("top64 by path norm",np.sort(order[-64:]))
    print("boundary [ID, path, incoming norm, outgoing norm]",
          np.c_[order[48:80],path[order[48:80]],c6norm[order[48:80]],f1norm[order[48:80]]])
    out=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    hpath=np.linalg.norm(W[p+"_fc1_w"],axis=1)*np.linalg.norm(out,axis=0)
    print("fc1 path top64 overlap with update mask",len(set(np.argsort(hpath)[-64:])&set(h)))
    save[p+"_conv6"]=np.sort(order[-64:])
    save[p+"_conv_score"]=path
    save[p+"_fc1"]=h
np.savez("/work/path_design.npz",**save)
