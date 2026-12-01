# WHY: Summarize EXECUTE-returned arrays and inspect supplied-weight structure; do not run or fit a network.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
r=np.load("/work/pass_1.npz")
print("Saved keys:",r.files)
for s in ("base","A","B"):
    print("\n",s)
    for k in ("conv5","conv6","pooled","fc1","outputs"):
        a=r[s+"__"+k]
        print(k,"min,max,mean,std",a.min(),a.max(),a.mean(),a.std(),
              "zero fraction",np.mean(a==0))
        if k=="conv6":
            means=a.mean(axis=(0,2,3)); maxima=a.max(axis=(0,2,3))
            print("conv6 mean quantiles",np.quantile(means,[0,.1,.25,.5,.75,.9,1]),
                  "all-zero channels",np.where(maxima==0)[0])
            print("positive fraction by channel",np.quantile(np.mean(a>0,axis=(0,2,3)),[0,.1,.25,.5,.75,.9,1]))
        if k=="fc1":
            print("active per input",np.count_nonzero(a,axis=1))
            print("active at least once",np.count_nonzero(a.max(0)), "active for all",np.count_nonzero(a.min(0)))
            print("unit maxima",a.max(0))
for s in ("A","B"):
    f=np.asarray(W[s+"_fc1_w"])
    c=np.asarray(W[s+"_fc2_w"])
    c=c-c.mean(0,keepdims=True)
    print("\n",s,"fc2 discriminative column norm",np.quantile(np.linalg.norm(c,axis=0),[0,.1,.25,.5,.75,.9,1]))
    print(s,"fc1 row weight/bias importance",np.quantile(np.linalg.norm(c,axis=0)*np.sqrt((f*f).sum(1)+W[s+"_fc1_b"]**2),[0,.1,.25,.5,.75,.9,1]))
    cv=np.asarray(W[s+"_conv6_w"]).reshape(128,-1)
    print(s,"conv6 weight sums",np.quantile(cv.sum(1),[0,.1,.25,.5,.75,.9,1]))
    print(s,"conv6 relative delta norms",np.quantile(np.linalg.norm(cv-W["base_conv6_w"].reshape(128,-1),axis=1)/np.linalg.norm(cv,axis=1),[0,.1,.25,.5,.75,.9,1]))
