# WHY: Decompose weight updates and compare their directions; all objectives and statistics depend only on supplied weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for s in ["A","B"]:
    print("\n",s)
    dc=(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    df=W[s+"_fc1_w"]-W["base_fc1_w"]
    for label,d in [("conv6",dc),("fc1",df)]:
        print(label,"negative delta fractions quant",np.quantile((d<0).mean(1),[0,.1,.25,.5,.75,.9,1]))
        norms=np.linalg.norm(d,axis=1)
        for subset,ix in [("small",np.argsort(norms)[:64]),("large",np.argsort(norms)[64:])]:
            u,sv,vt=np.linalg.svd(d[ix],full_matrices=False)
            print(label,subset,"top sv",sv[:12],"tail",sv[-3:])
            print(label,subset,"cos first-left ones",abs(u[:,0].sum())/8,
                  "top right mean",vt[0].mean(),"min/max",vt[0].min(),vt[0].max())
    for i in [0,4,5,11,18,31,44,76,89,119]:
        print("index",i,"conv6 delta min/max/negativefrac",dc[i].min(),dc[i].max(),(dc[i]<0).mean(),
              "fc1 delta min/max/negativefrac",df[i].min(),df[i].max(),(df[i]<0).mean())
    # Approximate classification-relevant linear composition is a product of weights, not a network evaluation.
    head=W[s+"_fc2_w"]-W[s+"_fc2_w"].mean(0,keepdims=True)
    eff=head@W[s+"_fc1_w"]
    print("fc2 times fc1 column norm quant",np.quantile(np.linalg.norm(eff,axis=0),[0,.1,.25,.5,.75,.9,1]))
    c=W[s+"_conv6_w"].reshape(128,-1)
    print("linear composed conv6 energy",np.linalg.norm(eff@c),"operator singulars",np.linalg.svd(eff@c,compute_uv=False))
