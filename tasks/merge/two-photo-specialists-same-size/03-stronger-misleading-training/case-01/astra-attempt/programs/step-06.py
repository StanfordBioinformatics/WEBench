# WHY: Decompose weight changes and compare their structure with already measured diagnostics.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
r=np.load("/work/pass_1.npz")
save={}
for p in ["A","B"]:
    for layer,act in [("conv6","pooled"),("fc1","fc1")]:
        x=W[p+"_"+layer+"_w"].reshape(128,-1)
        base=W["base_"+layer+"_w"].reshape(128,-1)
        d=x-base
        u,s,vt=np.linalg.svd(d,full_matrices=False)
        coeff=u[:,:3]*s[:3]
        save[p+"_"+layer+"_coeff"]=coeff
        save[p+"_"+layer+"_vt"]=vt
        means=r[p+"__"+act].mean(0)
        print("\n",p,layer,"columns: index, top delta coeffs, residual norm, mean probe activation")
        rem=np.linalg.norm(d-coeff@vt[:3],axis=1)
        for i in range(128):
            print(i, *np.round(coeff[i],3), round(rem[i],3), round(float(means[i]),3))
        if layer=="conv6":
            print("right singular channel sums", vt[:2].reshape(2,128,7).sum(2))
            print("bias cos modes",u[:,:5].T@W[p+"_conv6_b"])
        else:
            print("right singular vectors first 3",vt[:3])
np.savez("/work/decomp.npz",**save)
