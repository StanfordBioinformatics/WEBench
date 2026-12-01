# WHY: Analyze signs and dominant directions of weights to test a possible linearization mechanism; no inputs or activations are computed.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
qs=[0,.05,.25,.5,.75,.95,1]
for s in ["base","A","B"]:
    c=W[s+"_conv6_w"].reshape(128,-1)
    t=W[s+"_fc1_w"]
    print("\n",s)
    for name,v in [("c6",c),("fc1",t)]:
        print(name,"entry mean/std",v.mean(),v.std(),"positive fraction",(v>0).mean())
        print(name,"row sums",np.quantile(v.sum(1),qs))
        print(name,"col sums",np.quantile(v.sum(0),qs))
        u,d,vt=np.linalg.svd(v,full_matrices=False)
        print(name,"top left quant",np.quantile(u[:,0],qs),"top right quant",np.quantile(vt[0],qs))
        print(name,"cos left/right to ones",u[:,0].sum()/np.sqrt(v.shape[0]),vt[0].sum()/np.sqrt(v.shape[1]))
    print("fc1 biases quant",np.quantile(W[s+"_fc1_b"],qs))
    print("conv6 biases quant",np.quantile(W[s+"_conv6_b"],qs))
    print("fc1 row sum detailed",t.sum(1))
    if s!="base":
        dc=c-W["base_conv6_w"].reshape(128,-1)
        u,d,vt=np.linalg.svd(dc,full_matrices=False)
        if u[:,0].sum()<0: u[:,0]*=-1; vt[0]*=-1
        print("delta c6 top left quant",np.quantile(u[:,0],qs),"right quant",np.quantile(vt[0],qs))
        print("delta c6 mean",dc.mean(),"left ones cos",u[:,0].sum()/np.sqrt(128),
              "right ones cos",vt[0].sum()/np.sqrt(896))
        print("fc1 times dominant conv6 left: quant",np.quantile(t@u[:,0],qs))
        print("fc1 times own conv6 row sums quant",np.quantile(t@c.sum(1),qs))
print("conv5 mean/sum statistics",
      np.quantile(W["base_conv5_w"].reshape(128,-1).sum(1),qs),
      np.quantile(W["base_conv5_b"],qs))
