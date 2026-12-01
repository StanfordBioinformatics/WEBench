# WHY: Infer structural channel groups from training-induced weight changes, not activation-based fitting.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for s in ["A","B"]:
    print("\n",s)
    d6=W[s+"_conv6_w"].reshape(128,-1)-W["base_conv6_w"].reshape(128,-1)
    u,z,v=np.linalg.svd(d6,full_matrices=False)
    c=u[:,0]*z[0]*(1 if v[0].sum()>0 else -1)
    df=W[s+"_fc1_w"]-W["base_fc1_w"]
    cn=np.linalg.norm(df,axis=0)
    print("Sorted outgoing-column delta norms",np.sort(cn))
    print("id, outgoing-column delta norm, leading c6 delta coefficient:")
    print(np.stack([np.arange(128),cn,c],axis=1)[np.argsort(cn)])
    pos=(c<-.8).astype(float)
    print("c6 boost candidate count",int(pos.sum()))
    dproj=df@pos/np.sqrt(pos.sum())
    fproj=W[s+"_fc1_w"]@pos/np.sqrt(pos.sum())
    print("fc1 delta projection sorted",np.sort(dproj))
    print("fc1 projection sorted",np.sort(fproj))
    print("fc1 id, weight projection, delta projection, delta bias, output-column norm:")
    print(np.stack([np.arange(128),fproj,dproj,W[s+"_fc1_b"]-W["base_fc1_b"],
                    np.linalg.norm(W[s+"_fc2_w"],axis=0)],axis=1)[np.argsort(fproj)])
