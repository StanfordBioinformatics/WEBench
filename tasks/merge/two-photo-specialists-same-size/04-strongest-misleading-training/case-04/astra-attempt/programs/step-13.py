# WHY: Measure weight-only pruning uncertainty and spectra of composed linear-path kernels.
import numpy as np
geo=np.load("/work/weight_geometry.npz")
records=[]; info={}
for s in ["A","B"]:
    c=geo[s+"_coord"]; f=W[s+"_fc1_w"];o=W[s+"_fc2_w"]
    oc=o-o.mean(0,keepdims=True)
    on=np.linalg.norm(oc,axis=0);fn=np.linalg.norm(f,axis=1)
    proj=f[:,c[:,0]<-.8].sum(1)/np.sqrt(sum(c[:,0]<-.8))
    db=W[s+"_fc1_b"]-W["base_fc1_b"]
    p6=(c[:,0]<-.8)&(geo[s+"_shrink"]<-.20)
    n6=(c[:,0]>-.5)&(c[:,1]>.30 if s=="A" else c[:,1]<-.30)&(geo[s+"_residual"]<.65)
    p1=(fn<1.10)&(proj>.10)
    n1=(proj<-.04)&(db<=.025)&(on<.24)
    for j in np.flatnonzero(n1):
        # Ratio of downstream strength to weight-space sign margin.
        risk=on[j]*fn[j]/abs(proj[j])
        records.append((risk,s,int(j),float(proj[j]),float(on[j]),float(fn[j]),
                        float(np.max(abs(oc[:,j]))),float(db[j])))
    info[s]=dict(p6=p6,n6=n6,p1=p1,n1=n1)
records.sort(reverse=True)
print("risk, source, id, projection, output norm, input norm, output max, bias delta")
for rec in records[:20]: print(rec)
for rec in records[:5]:
    info[rec[1]]["n1"][rec[2]]=False
C=[]; scales=[]; total_n6=0;total_n1=0
saved={}
for s in ["A","B"]:
    d=info[s]
    for k,v in d.items():saved[s+"_"+k]=v
    n6=np.flatnonzero(~(d["p6"]|d["n6"]))
    p6=np.flatnonzero(d["p6"])
    n1=np.flatnonzero(~(d["p1"]|d["n1"]))
    p1=np.flatnonzero(d["p1"])
    o=W[s+"_fc2_w"][:7]-W[s+"_fc2_w"][7]
    L=o[:,p1]@W[s+"_fc1_w"][p1]
    P=np.concatenate([W[s+"_fc1_w"][n1],L],axis=0)
    C.append(P[:,p6]@W[s+"_conv6_w"][p6].reshape(len(p6),-1))
    sc=np.r_[np.maximum(np.linalg.norm(o[:,n1],axis=0),.1),np.ones(7)]
    scales.append(sc)
    total_n6+=len(n6);total_n1+=len(n1)
    print(s,"c6 positive, omitted, retained",len(p6),sum(d["n6"]),len(n6),
          "fc1 positive, omitted, retained",len(p1),sum(d["n1"]),len(n1))
C=np.concatenate(C);scale=np.concatenate(scales)
sv=np.linalg.svd(C*scale[:,None],compute_uv=False)
r=127-total_n6
print("c6 retained",total_n6,"linear rank budget",r,"plus one carrier")
print("fc1 retained",total_n1,"plus 14 contrast units and one carrier")
print("composed linear singular values",sv)
print("weighted matrix residual fraction",np.linalg.norm(sv[r:])/np.linalg.norm(sv))
np.savez("/work/gate_design.npz",**saved)
