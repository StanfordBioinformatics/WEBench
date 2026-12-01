# WHY: Analyze fc1 update support and output-weight structure, entirely from weights.
import numpy as np
w=np.load("/work/source_weights.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=200)
out={}
for s in ["A","B"]:
    d=w[s+"_fc1_w"]-w["base_fc1_w"]
    rn=np.linalg.norm(d,axis=1); cn=np.linalg.norm(d,axis=0)
    head=w[s+"_fc2_w"]; hc=head-head.mean(0)
    print("\n",s,"row delta sorted",np.sort(rn))
    print(s,"column delta sorted",np.sort(cn))
    print("Column ranking (index, norm):",[(int(i),round(cn[i],4)) for i in np.argsort(-cn)])
    for t in [0,1e-8,1e-6,1e-4,.001,.01]:
        print("abs delta <=",t,"row counts quantiles",np.quantile((abs(d)<=t).sum(1),[0,.25,.5,.75,1]),
              "col counts quantiles",np.quantile((abs(d)<=t).sum(0),[0,.25,.5,.75,1]))
    print("head max abs sorted",np.sort(abs(head).max(0)))
    for k in [32,40,48,56,64]:
        ix=np.argsort(-cn)[:k]
        pos=(w[s+"_fc1_w"][:,ix]>0).mean(1)
        print("top col",k,"positive row fractions",np.quantile(pos,[0,.1,.25,.5,.75,.9,1]))
    out[s+"_row_delta"]=rn; out[s+"_col_delta"]=cn
np.savez("/work/update_statistics.npz",**out)
