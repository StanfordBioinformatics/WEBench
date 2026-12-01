# WHY: Summarize EXECUTE measurements and associated weight statistics without fitting.
import numpy as np
r=np.load("/work/pass_1.npz")
print(r.files)
np.set_printoptions(precision=3,suppress=True,linewidth=160)
for p in ["base","A","B"]:
    print("\n",p)
    for l in ["conv5","conv6","pooled","fc1"]:
        a=r[p+"__"+l]
        axes=(0,2,3) if a.ndim==4 else (0,)
        mx=a.max(axis=axes)
        mean=a.mean(axis=axes)
        print(l,"nonzero channels",np.sum(mx>0),"nonzero fraction",np.mean(a>0),
              "mean q",np.quantile(mean,[0,.25,.5,.75,.9,1]),"max q",np.quantile(mx,[0,.25,.5,.75,.9,1]))
        if l in ["conv6","fc1"]:
            print("active indices",np.where(mx>0)[0])
            print("maxima",mx)
            if p!="base":
                mat=W[p+("_conv6_w" if l=="conv6" else "_fc1_w")].reshape(128,-1)
                base=W["base"+("_conv6_w" if l=="conv6" else "_fc1_w")].reshape(128,-1)
                print("inactive/active delta norms",np.linalg.norm(mat[mx==0]-base[mx==0]),
                      np.linalg.norm(mat[mx>0]-base[mx>0]))
    print("logits",r[p+"__outputs"])
