# WHY: Compute weight-only composition and suppression diagnostics; no network is evaluated.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
out={}
for p in ["A","B"]:
    c=W[p+"_conv6_w"].reshape(128,-1)
    dc=c-W["base_conv6_w"].reshape(128,-1)
    f=W[p+"_fc1_w"]
    df=f-W["base_fc1_w"]
    head=W[p+"_fc2_w"]
    cb=W[p+"_conv6_b"]
    fb=W[p+"_fc1_b"]
    c5=W["base_conv5_w"].reshape(128,-1)
    csum=W[p+"_conv6_w"].sum(axis=(2,3))
    scores={
        "c_delta_negfrac":np.mean(dc<0,axis=1),
        "c_delta_mean_ratio":-dc.sum(1)/np.linalg.norm(dc,axis=1)/np.sqrt(dc.shape[1]),
        "c_composed_norm":np.linalg.norm(csum@c5,axis=1),
        "c_affine_bias":csum@W["base_conv5_b"]+cb,
        "f_norm":np.linalg.norm(f,axis=1),
        "f_delta_negfrac":np.mean(df<0,axis=1),
        "f_composed_norm":np.linalg.norm(f@c,axis=1),
        "f_affine_bias":f@cb+fb,
        "f_delta_norm":np.linalg.norm(df,axis=1),
    }
    print("\n",p)
    for name,s in scores.items():
        print(name,"sorted values",np.sort(s))
        if name in ["c_delta_negfrac","c_affine_bias","f_composed_norm","f_norm"]:
            print("index order",np.argsort(s))
        out[p+"_"+name]=s
np.savez("/work/weight_diagnostics.npz",**out)
