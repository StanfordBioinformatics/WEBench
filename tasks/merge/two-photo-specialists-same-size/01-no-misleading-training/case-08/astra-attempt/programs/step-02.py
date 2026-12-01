# WHY: Analyze parameter differences, bias distributions, and row structure using weights only.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
for name in ("conv6_w","conv6_b","fc1_w","fc1_b","fc2_w","fc2_b"):
    print("\n", name)
    for p in ("base","A","B"):
        a = W[p+"_"+name]
        print(p, "quantiles", np.quantile(a,[0,.05,.25,.5,.75,.95,1]))
    if name not in ("fc2_w","fc2_b"):
        a,b,c = (W[p+"_"+name] for p in ("base","A","B"))
        print("delta norms A-base, B-base, A-B:", *(np.linalg.norm(d) for d in (b-a,c-a,b-c)))
        if a.ndim >= 2:
            for p,d in (("A-base",b-a),("B-base",c-a),("A-B",b-c)):
                s=np.linalg.svd(d.reshape(128,-1),compute_uv=False)
                print(p, "sv",s[:16], "tail",s[-5:], "cum energy", [(k, round(np.sum(s[:k]**2)/np.sum(s*s),5)) for k in (1,2,4,8,16,32,64)])
print("\nconv6 biases")
for p in ("base","A","B"):
    print(p, W[p+"_conv6_b"])
print("\nfc1 row statistics")
for p in ("base","A","B"):
    a=W[p+"_fc1_w"]
    print(p, "row sums",np.quantile(a.sum(1),[0,.1,.25,.5,.75,.9,1]),
          "positive fraction",np.mean(a>0),
          "row norms",np.quantile(np.linalg.norm(a,axis=1),[0,.1,.25,.5,.75,.9,1]))
