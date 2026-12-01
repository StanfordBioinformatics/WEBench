# WHY: Characterize shared versus class-specific output-weight components; no network evaluation.
import numpy as np
w=np.load("/work/weights.npz"); A=w["fc1_w"]; a=w["fc1_b"]; B=w["fc2_w"]; b=w["fc2_b"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
D=np.array([0,2,3,4,5,6,7,9,10]); T=np.array([1,8,11])
groups=[[0,1,5,6],[4,7,8,10],[2,3,9,11]]
q=B[D].mean(0); t=B[T].mean(0); v=t-q
print("v percentiles",np.percentile(v,[0,5,10,25,50,75,90,95,100]),"negative count",sum(v<0))
print("B[:, strongest negative-shift columns]")
ix=np.argsort(q)[:16]; print(ix); print(B[:,ix])
print("B centered across dropped row norms",np.linalg.norm(B-q,axis=1))
C=B.copy(); C[D]+=v
print("C balanced row norms",np.linalg.norm(C-C.mean(0),axis=1))
print("C balanced correlation\n",np.corrcoef(C))
print("C balanced BA correlations\n",np.corrcoef(C@A))
print("column mean +/- across [targets,dropped] grouped by Arowmean")
m=A.mean(1)
for low,hi in [(-1,-.02),(-.02,-.01),(-.01,0),(0,.01),(.01,.03),(.03,1)]:
 j=np.where((m>=low)&(m<hi))[0]
 print(low,hi,len(j),"q t v",q[j].mean(),t[j].mean(),v[j].mean(),"A-bias",a[j].mean())
print("relative scalar weight alignments per group")
for g,j in zip(groups,T):
 k=[i for i in g if i!=j]
 print(g,"norm mean D",np.linalg.norm(C[k].mean(0)),"norm target",np.linalg.norm(C[j]),"dot",C[k].mean(0)@C[j])
 print("within group centered gram\n",(C[g]-C[g].mean(0))@(C[g]-C[g].mean(0)).T)
print("conv6 biases percentiles",np.percentile(w["conv6_b"],[0,10,25,50,75,90,100]))
print("conv6 row norms percentiles",np.percentile(np.linalg.norm(w["conv6_w"].reshape(128,-1),axis=1),[0,10,25,50,75,90,100]))
print("attn_q norm stats",np.linalg.norm(w["attn_q"]),np.percentile(w["attn_q"],[0,25,50,75,100]))
print("fc1 row means correlation output group contrast")
for g,j in zip(groups,T):
 k=[i for i in g if i!=j]
 print(g,np.corrcoef(A.mean(1),B[j]-B[k].mean(0))[0,1])
