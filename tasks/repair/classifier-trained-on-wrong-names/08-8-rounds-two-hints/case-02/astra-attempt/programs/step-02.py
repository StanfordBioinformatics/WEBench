# WHY: Compare weight-derived common components and correlations, without evaluating the network.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
D=np.load("/work/source_heads.npz")
A,a,B,b,M=(D[k] for k in ["A","a","B","b","M"])
bad=np.flatnonzero(M.sum(1)>0)
good=np.flatnonzero(M.sum(0)>0)
m=A.mean(1)
bm=B[bad].mean(0); gm=B[good].mean(0); avg=B.mean(0)
print("bad/good", bad,good)
for name,v in [("mean_bad",bm),("mean_good",gm),("mean_all",avg),
               ("mean_bad - mean_good",bm-gm),("fc1_row_means",m),
               ("fc1_bias",a)]:
    print(name,"mean/std/norm",v.mean(),v.std(),np.linalg.norm(v),
          "quantiles",np.quantile(v,[0,.1,.25,.5,.75,.9,1]))
X=np.stack([m,a,bm,gm,avg,B.std(0),np.linalg.norm(A,axis=1)])
print("Correlations [Arowmean,Abias,Bbadmean,Bgoodmean,Ballmean,Bcolstd,Arownorm]:\n",np.corrcoef(X))
print("fc2 row means and bias:")
print(np.column_stack([B.mean(1),b]))
print("mean bad bias",b[bad].mean(),"mean good bias",b[good].mean())
print("fc2 total common-component norm",np.sqrt(12)*np.linalg.norm(avg))
print("fc2 mean centered columns row gram:\n",(B-B.mean(0))@(B-B.mean(0)).T)
# The common softmax-row gauge provides an estimate of a shared fault in nine rows.
q_all=(4/3)*avg
q_bad=bm
for name,q in [("4/3 mean all",q_all),("mean bad",q_bad)]:
    C=B.copy(); C[bad]-=q
    print("\nEstimate",name,"q mean/std",q.mean(),q.std())
    print("repaired row means:",C.mean(1))
    print("repaired row norms:",np.linalg.norm(C,axis=1))
    print("repaired centered row norms:",np.linalg.norm(C-C.mean(1,keepdims=True),axis=1))
print("fc1 means + biases + fc2 common components, row index ordered by mean")
idx=np.argsort(m)
print(np.column_stack([idx,m[idx],a[idx],bm[idx],gm[idx],avg[idx]]))
