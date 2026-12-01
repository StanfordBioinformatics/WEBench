# WHY: Separate weakly developed head units from strong ones and compare output-row statistics using weights only.
import numpy as np
a=np.asarray(W["fc2_w"]); f=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
s=f.sum(1); n=np.linalg.norm(f,axis=1)
cm=a.mean(0); cn=np.linalg.norm(a,axis=0)
print("fc1 row sum quantiles",np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
print("fc1 norm quantiles",np.quantile(n,[0,.1,.25,.5,.75,.9,1]))
print("fc2 column mean quantiles",np.quantile(cm,[0,.1,.25,.5,.75,.9,1]))
print("correlations [fc1sum,fc1norm,fc1bias,fc2mean,fc2norm]")
print(np.round(np.corrcoef(np.stack([s,n,b,cm,cn])),3))
for desc,mask in [
    ("all",np.ones(128,bool)),
    ("fc1sum>0",s>0),("fc1sum>median",s>np.median(s)),
    ("fc1norm>median",n>np.median(n)),
    ("fc2norm>median",cn>np.median(cn)),
    ("fc2mean<median",cm<np.median(cm))
]:
    print(desc,"n",mask.sum())
    print("means",np.round(a[:,mask].mean(1),5))
    print("maxima",np.round(a[:,mask].max(1),5))
print("fc2 row correlations")
print(np.round(np.corrcoef(a),3))
for j in range(12):
    ids=np.argsort(a[j])[-10:]
    print("row",j,"top weights",np.round(a[j,ids],4),"fc1sums",np.round(s[ids],2))
