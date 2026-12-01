# WHY: Investigate structured channel groups and their weight ranks; no activations are used in these calculations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
save={}
for s in ["A","B"]:
    d=W[s+"_conv6_w"].reshape(128,-1)-W["base_conv6_w"].reshape(128,-1)
    u,sv,vt=np.linalg.svd(d,full_matrices=False)
    v=vt[0].copy()
    if v.mean()<0: v=-v
    coeff=d@v
    print("\n",s,"conv6 sorted delta coefficients:")
    print(np.array(sorted(enumerate(coeff),key=lambda x:x[1])))
    for t in [-.4,-.5,-.55,-.6,-.65]:
        ids=np.flatnonzero(coeff<t)
        print("threshold",t,"count",len(ids))
    # Weight-only dominant-direction diagnostics for the following layer.
    wfc=W[s+"_fc1_w"]
    print("fc1 times negative conv6-delta coefficient vector",-wfc@coeff)
    print("fc1-delta times same vector",-(wfc-W["base_fc1_w"])@coeff)
    pos=np.flatnonzero(coeff<-.55)
    other=np.flatnonzero(coeff>=-.55)
    for name,mat in [("conv6 proposed affine rows",W[s+"_conv6_w"].reshape(128,-1)[pos]),
                     ("fc1 proposed affine-input columns",wfc[:,pos]),
                     ("fc1 other-input columns",wfc[:,other])]:
        print(name,"shape",mat.shape,"singular values",np.linalg.svd(mat,compute_uv=False))
    save[s+"_conv6_coeff"]=coeff
np.savez("/work/weight_diagnostics.npz",**save)
