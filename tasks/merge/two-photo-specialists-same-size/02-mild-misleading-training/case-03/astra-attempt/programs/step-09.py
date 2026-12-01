# WHY: Inspect weight ranks and analyze recorded activation correlations; this does not evaluate or fit a network.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=170)
for layer in ["conv1","conv2","conv3","conv4","conv5"]:
    m=W["base_"+layer+"_w"].reshape(W["base_"+layer+"_w"].shape[0],-1)
    sv=np.linalg.svd(m,compute_uv=False)
    print(layer,"singular values",sv)
    print("positive coefficient fractions",np.quantile((m>0).mean(1),[0,.1,.5,.9,1]))
p=np.load("/work/pass_1.npz")
for s in ["A","B"]:
    h=p[s+"__fc1"]
    hc=h-h.mean(0)
    sd=np.linalg.norm(hc,axis=0)
    corr=hc.T@hc/np.maximum(sd[:,None]*sd[None,:],1e-30)
    np.fill_diagonal(corr,0)
    print(s,"fc1 maximum correlation quantiles",np.quantile(corr.max(1),[0,.1,.25,.5,.75,.9,1]))
    ix=np.where((corr>.995).sum(1)>20)[0]
    print("large correlated subset",len(ix),ix)
    if len(ix):
        print("h first 12 correlated columns\n",h[:,ix[:12]])
        print("weight-only subset singular values",
              np.linalg.svd(W[s+"_fc1_w"][ix],compute_uv=False))
    c=W[s+"_conv6_w"].reshape(128,-1)
    d=c-W["base_conv6_w"].reshape(128,-1)
    for r in [0,3,8,33,69,83,94,106]:
        print(s,r,"conv6 kernel axis sums",W[s+"_conv6_w"][r].sum((0,2)))
