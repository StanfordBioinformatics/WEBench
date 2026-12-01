# WHY: Diagnose algebraic structure and sign patterns using weights only.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
for k in ("base_conv5_w","base_conv5_b","base_conv6_b","base_fc1_b"):
    a=W[k]
    print(k, "min/max/norm", a.min(), a.max(),np.linalg.norm(a))
for s in ("base","A","B"):
    c=W[s+"_conv6_w"].reshape(128,-1); b=W[s+"_conv6_b"]
    f=W[s+"_fc1_w"]; fb=W[s+"_fc1_b"]; out=W[s+"_fc2_w"]
    print("\n",s)
    print("conv6 bias",b)
    print("conv6 row norms",np.linalg.norm(c,axis=1))
    print("conv6 positive fractions",np.mean(c>0,axis=1))
    print("conv6 singular values",np.linalg.svd(c,compute_uv=False)[::8])
    print("fc1 singular values",np.linalg.svd(f,compute_uv=False)[::8])
    print("fc1 positive fractions",np.mean(f>0,axis=1))
    print("fc1 bias",fb)
    cn=c/(np.linalg.norm(c,axis=1)[:,None]+1e-30)
    corr=cn@cn.T; np.fill_diagonal(corr,0)
    inds=np.unravel_index(np.argsort(np.abs(corr).ravel())[-12:],corr.shape)
    print("largest c6 correlations", list(zip(inds[0],inds[1],corr[inds])))
    print("fc2 column norm quantiles",np.quantile(np.linalg.norm(out-out.mean(axis=0),axis=0),[0,.1,.25,.5,.75,.9,1]))
