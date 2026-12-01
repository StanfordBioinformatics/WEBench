# WHY: Quantify weight-only separation margins for prospective channel roles.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
dg=np.load("/work/weight_diagnostics.npz")
for s in ["A","B"]:
    print("\nSOURCE",s)
    wc=W[s+"_conv6_w"].reshape(128,-1)
    dc=wc-W["base_conv6_w"].reshape(128,-1)
    u,sv,vt=np.linalg.svd(dc,full_matrices=False)
    direction=-vt[0]*np.sign(vt[0].mean())
    cos=wc@direction/np.linalg.norm(wc,axis=1)
    order=np.argsort(-cos)
    print("conv6 ranked index / cosine:")
    print(np.c_[order,cos[order]])
    wf=W[s+"_fc1_w"]; w0=W["base_fc1_w"]
    ratio=np.linalg.norm(wf,axis=1)/np.linalg.norm(w0,axis=1)
    proj=-wf@dg[s+"_conv6_coeff"]
    delta=np.linalg.norm(wf-w0,axis=1)
    print("fc1 index / trained-base norm ratio / delta norm / direction projection:")
    order=np.argsort(ratio)
    print(np.c_[order,ratio[order],delta[order],proj[order]])
