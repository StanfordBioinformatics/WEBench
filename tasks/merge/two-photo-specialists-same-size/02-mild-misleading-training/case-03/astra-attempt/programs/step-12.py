# WHY: Analyze saved diagnostics and weight-only layer products for possible algebraic compression.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=165)
p=np.load("/work/pass_2.npz")
for layer in ["pooled","fc1"]:
    a=p["base__"+layer]
    print("base",layer,"active counts",np.sum(a>0,axis=1),
          "mean quantiles",np.quantile(a.mean(0),[0,.1,.25,.5,.75,.9,1]))
    print("means",a.mean(0))
for s in ["A","B"]:
    c=W[s+"_conv6_w"].reshape(128,-1)
    cb=W[s+"_conv6_b"]
    f=W[s+"_fc1_w"]; fb=W[s+"_fc1_b"]
    prod=f@np.c_[c,cb]+np.c_[np.zeros((128,896)),fb]
    print(s,"product row norm quantiles",np.quantile(np.linalg.norm(prod,axis=1),[0,.1,.25,.5,.75,.9,1]))
    sv=np.linalg.svd(prod,compute_uv=False)
    print(s,"product singular values",sv[:25])
    carrier=np.argsort(c.sum(1))[-3:]
    score=f[:,carrier].sum(1)
    task=np.where(score>0)[0]; other=np.where(score<=0)[0]
    print(s,"positive-carrier-weight rows",len(task),task)
    print(s,"other product sv",np.linalg.svd(prod[other],compute_uv=False)[:15])
    print(s,"other fc1 sv",np.linalg.svd(f[other],compute_uv=False)[:15])
    print(s,"task product sv",np.linalg.svd(prod[task],compute_uv=False)[:15])
    print(s,"carrier sums sorted",np.sort(score))
