# WHY: Inspect common updates across weight-defined neuron subsets, using no activation data to select or fit weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
joint=np.concatenate([(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1) for s in ["A","B"]])
_,_,v=np.linalg.svd(joint,full_matrices=False)
q=v[0]
if q.sum()>0:q=-q
for s in ["A","B"]:
    f=W[s+"_fc1_w"]; d=f-W["base_fc1_w"]
    quiet=np.argsort(np.linalg.norm(d,axis=1))[:64]
    other=np.argsort(np.linalg.norm(d,axis=1))[64:]
    z=W[s+"_conv6_w"].reshape(128,-1)@q
    md=d[quiet].mean(0)
    print("\n",s,"quiet fc1 mean update per input column",md)
    for name,m in [("large positive q",z>.5),("large negative q",z<-.5),("small q",abs(z)<=.5)]:
        print(name,"count",m.sum(),"quiet mean update quant",np.quantile(md[m],[0,.25,.5,.75,1]),
              "mean final fc1 column sums",f[quiet][:,m].mean())
    print("quiet fc1 row update sum quantiles",np.quantile(d[quiet].sum(1),[0,.25,.5,.75,1]))
    print("quiet fc1 mean update correlation with q",np.corrcoef(md,z)[0,1])
    print("quiet mean update correlation with old column means",np.corrcoef(md,W["base_fc1_w"][quiet].mean(0))[0,1])
    print("quiet final fc1 columns norms large/small q",
          np.quantile(np.linalg.norm(f[quiet][:,z>.5],axis=0),[0,.25,.5,.75,1]),
          np.quantile(np.linalg.norm(f[quiet][:,abs(z)<=.5],axis=0),[0,.25,.5,.75,1]))
