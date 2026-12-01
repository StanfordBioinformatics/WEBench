# WHY: Analyze shared head-weight directions and their alignment, without computing activations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.array(W["fc1_w"]); a=np.array(W["fc1_b"])
B=np.array(W["fc2_w"]); b=np.array(W["fc2_b"])
M=np.array(W["mislabel_matrix"])
bad=np.flatnonzero(M.sum(1)); good=np.flatnonzero(M.sum(1)==0)
Ac=A-A.mean(1,keepdims=True)
Bc=B-B.mean(1,keepdims=True)
print("bad/good",bad,good)
print("centered fc2 Gram\n",Bc@Bc.T)
print("head summary by hidden unit: id, fc1 mean, fc1 centered norm, fc1 bias, bad mean, good mean")
T=np.c_[np.arange(128),A.mean(1),np.linalg.norm(Ac,axis=1),a,B[bad].mean(0),B[good].mean(0)]
print(T[np.argsort(A.mean(1))])
directions={
 "fc1_rowmean":A.mean(1),
 "fc1_bias":a,
 "bad_mean":B[bad].mean(0),
 "good_mean":B[good].mean(0),
 "all_mean":B.mean(0),
 "bad_good_diff":B[bad].mean(0)-B[good].mean(0),
}
print("Direction stats")
for k,v in directions.items():
 print(k,"mean",v.mean(),"std",v.std(),"norm",np.linalg.norm(v))
print("direction correlation",list(directions))
print(np.corrcoef(list(directions.values())))
for k,v in directions.items():
 if k.startswith("fc1"):continue
 print(k, "positive fraction",np.mean(v>0),"quantiles",np.quantile(v,[0,.05,.25,.5,.75,.95,1]))
for label,mat in [("fc1",A),("fc1c",Ac),("fc2",B),("fc2c",Bc)]:
 u,s,vt=np.linalg.svd(mat,full_matrices=False)
 print(label,"singular values",s[:15])
 if label.startswith("fc2"):
  print("left singular directions\n",u[:,:5])
 print(label, "left overlaps with rowmeans", u[:,:12].T @ mat.mean(1))
