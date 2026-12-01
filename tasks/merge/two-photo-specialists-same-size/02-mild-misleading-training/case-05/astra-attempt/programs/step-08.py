# WHY: Identify common update directions and inspect positivity diagnostics without fitting behavior.
import numpy as np
w=np.load("/work/source_weights.npz"); p=np.load("/work/pass_1.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for s in ["A","B"]:
    print("\nSOURCE",s)
    for layer in ["conv6_w","fc1_w"]:
        d=(w[s+"_"+layer]-w["base_"+layer]).reshape(128,-1)
        norms=np.linalg.norm(d,axis=1)
        cos=d@d.T/np.maximum(np.outer(norms,norms),1e-30)
        np.fill_diagonal(cos,-1)
        print(layer,"nearest delta cosine quantiles",np.quantile(cos.max(1),[0,.25,.5,.75,.9,1]))
        ii=np.argsort(-cos.max(1))[:12]
        print("most similar",[(int(i),int(cos[i].argmax()),round(float(cos[i].max()),4)) for i in ii])
    h=p[s+"__fc1"]
    g=p[s+"__pooled"]
    print("fc1 per-unit (index, probe min, max, delta norm, delta mean)")
    d=w[s+"_fc1_w"]-w["base_fc1_w"]
    for i in range(128):
        print(i,round(h[:,i].min(),3),round(h[:,i].max(),3),
              round(np.linalg.norm(d[i]),3),round(d[i].mean(),4),end="; ")
    print("\nconv6 positive counts by mean threshold",
          [(t,int((g.mean(0)>t).sum())) for t in [0,1e-5,.001,.01,.05,.1,.2,.5,1]])
    print("fc1 always-positive",np.where(h.min(0)>0)[0])
    print("fc1 always >.2",np.where(h.min(0)>.2)[0])
    print("fc1 always >.5",np.where(h.min(0)>.5)[0])
