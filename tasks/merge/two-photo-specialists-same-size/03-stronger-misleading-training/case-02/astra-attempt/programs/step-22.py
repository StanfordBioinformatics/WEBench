# WHY: Measure weight-only filter similarity and downstream sensitivity before designing a fixed-width neuron merge.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=4,suppress=True,linewidth=180)
F=[]; O=[]; meta=[]
for s in ["A","B"]:
    keep=np.sort(np.argsort(np.linalg.norm(W[s+"_fc1_w"]-W["base_fc1_w"],axis=1))[-64:])
    c=W[s+"_conv6_w"].reshape(128,-1)
    b=W[s+"_conv6_b"]
    v=np.column_stack([c,b])
    head=W[s+"_fc2_w"][:,keep]
    head=head-head.mean(0)
    out=W[s+"_fc1_w"][keep]
    scale=np.linalg.norm(head,axis=0)
    sensitivity=np.linalg.norm(out*scale[:,None],axis=0)
    F.append(v); O.append(sensitivity)
    meta.append(keep)
v=np.concatenate(F)
n=np.linalg.norm(v,axis=1)
c=v@v.T/(n[:,None]*n[None,:])
np.fill_diagonal(c,-1)
for label,mat in [("A internal",c[:128,:128]),("B internal",c[128:,128:]),("A to B",c[:128,128:])]:
    print(label,"nearest positive cosine quant",np.quantile(mat.max(1),[0,.1,.25,.5,.75,.9,1]))
sim=c[:128,128:]
ia,ib=linear_sum_assignment(-sim)
print("one-to-one cross match cosine quant",np.quantile(sim[ia,ib],[0,.1,.25,.5,.75,.9,1]))
print("same-index cross cosine quant",np.quantile(np.diag(sim),[0,.1,.25,.5,.75,.9,1]))
for s,sen,keep in zip(["A","B"],O,meta):
    print(s,"conv6 path sensitivity quant",np.quantile(sen,[0,.1,.25,.5,.75,.9,1]),
          "least-sensitive indices",np.argsort(sen)[:32])
    print(s,"selected fc1 indices",keep)
np.savez("/work/merge_weight_analysis.npz",filters=v,sensitivity=np.concatenate(O),
         A_fc1_keep=meta[0],B_fc1_keep=meta[1])
