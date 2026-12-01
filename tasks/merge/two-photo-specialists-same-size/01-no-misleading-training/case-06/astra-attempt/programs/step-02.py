# WHY: Analyze signs, singular spectra, and per-unit weight structure without evaluating any network on inputs.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
for p in ("base","A","B"):
    print("\nNETWORK",p)
    for k in ("conv6_w","fc1_w"):
        a = np.asarray(W[p+"_"+k]).reshape(128,-1)
        b = np.asarray(W[p+"_"+k[:-1]+"b"])
        s=np.linalg.svd(a, compute_uv=False)
        print(k,"row sum q",np.quantile(a.sum(1),[0,.1,.25,.5,.75,.9,1]),
              "positive fraction",np.mean(a>0),"spectrum",s[:12],s[-8:])
        print("bias quantiles",np.quantile(b,[0,.1,.25,.5,.75,.9,1]),"positive",sum(b>0))
        print("row norm q",np.quantile(np.linalg.norm(a,axis=1),[0,.1,.25,.5,.75,.9,1]))
        if p!="base":
            d=a-np.asarray(W["base_"+k]).reshape(128,-1)
            ds=np.linalg.svd(d,compute_uv=False)
            print("delta spectrum",ds[:20],ds[-8:])
    v=np.asarray(W[p+"_fc2_w"])
    print("centered output column norm q",np.quantile(np.linalg.norm(v-v.mean(0),axis=0),[0,.1,.25,.5,.75,.9,1]))
    print("conv6 b",np.asarray(W[p+"_conv6_b"]))
    print("fc1 nonnegative rows",np.where((W[p+"_fc1_w"]>=0).all(1))[0],
          "nonpositive rows",np.where((W[p+"_fc1_w"]<=0).all(1))[0])
for k in ("conv6_w","fc1_w"):
    a=np.asarray(W["A_"+k]).reshape(128,-1)
    b=np.asarray(W["B_"+k]).reshape(128,-1)
    c=np.asarray(W["base_"+k]).reshape(128,-1)
    cos = np.sum(a*b,1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    dcos = np.sum((a-c)*(b-c),1)/(np.linalg.norm(a-c,axis=1)*np.linalg.norm(b-c,axis=1))
    print(k,"A/B row cos q",np.quantile(cos,[0,.1,.25,.5,.75,.9,1]),"delta cos q",np.quantile(dcos,[0,.1,.25,.5,.75,.9,1]))
