# WHY: Analyze layer biases, weight differences, and cross-layer structure using weights only.
import numpy as np
for layer in ["conv1","conv2","conv3","conv4","conv5","conv6","fc1","fc2"]:
    w,b=W["base_"+layer+"_w"], W["base_"+layer+"_b"]
    print(layer,"w norm",np.linalg.norm(w),"bias quantiles",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
for layer in ["conv6_w","fc1_w"]:
    print("\nDIFFERENCE SPECTRA",layer)
    for p,q in [("A","base"),("B","base"),("A","B")]:
        d=(W[p+"_"+layer]-W[q+"_"+layer]).reshape(128,-1)
        u,s,v=np.linalg.svd(d,full_matrices=False)
        print(p,q,"s[:24]",np.round(s[:24],4),"tail",np.round(s[::16],4))
        print("rank energy 1,2,4,8,16,32,64", [round(np.sum(s[:r]**2)/np.sum(s**2),5) for r in [1,2,4,8,16,32,64]])
for p in ["base","A","B"]:
    cw=W[p+"_conv6_w"].reshape(128,-1)
    cb=W[p+"_conv6_b"]
    fw=W[p+"_fc1_w"]
    fb=W[p+"_fc1_b"]
    ow=W[p+"_fc2_w"]; oc=ow-ow.mean(axis=0)
    print("\n",p)
    print("conv6 bias",np.round(cb,3))
    print("conv6 weight row sums",np.quantile(cw.sum(1),[0,.1,.25,.5,.75,.9,1]))
    print("fc1 row sums",np.quantile(fw.sum(1),[0,.1,.25,.5,.75,.9,1]))
    print("fc1 positive fraction per row",np.quantile((fw>0).mean(1),[0,.1,.25,.5,.75,.9,1]))
    print("fc1 outgoing centered column norms",np.quantile(np.linalg.norm(oc,axis=0),[0,.1,.25,.5,.75,.9,1]))
    print("conv6 outgoing col norms",np.quantile(np.linalg.norm(fw,axis=0),[0,.1,.25,.5,.75,.9,1]))
    print("fc1 bias corr incoming row sums",np.corrcoef(fb,fw.sum(1))[0,1])
print("conv6 biases correlation across nets", np.corrcoef(np.stack([W[p+"_conv6_b"] for p in ["base","A","B"]])))
