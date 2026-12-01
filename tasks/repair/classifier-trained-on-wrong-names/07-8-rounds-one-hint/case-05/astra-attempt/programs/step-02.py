# WHY: Analyze correlations and singular directions of weights only, to distinguish row-constant drift from retained class structure.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
m=A.mean(1); C=A-m[:,None]
groups=[[0,3,6,7],[4,8,9,10],[1,2,5,11]]
rec=[6,10,11]; supp=[i for i in range(12) if i not in rec]
print("fc1 rowmean correlation with fc1 bias", np.corrcoef(m,b)[0,1])
print("fc1 rowmean correlation with each fc2 row", np.corrcoef(np.vstack([m,B]))[0,1:])
print("fc1 bias correlation with each fc2 row", np.corrcoef(np.vstack([b,B]))[0,1:])
print("fc2 column means", B.mean(0))
print("fc2 row weight quantiles",np.quantile(B,[0,.05,.25,.5,.75,.95,1],axis=1).T)
print("fc1 row mean quantiles",np.quantile(m,[0,.1,.25,.5,.75,.9,1]))
print("fc1 column mean quantiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("mean sign fc1 positive/negative",np.sum(m>0),np.sum(m<0))
print("fc1 centered Gram eigvals", np.linalg.eigvalsh(C@C.T)[-20:][::-1])
print("fc1 m energy captured by centered-weight left-SVD")
u,s,v=np.linalg.svd(C,full_matrices=False)
print(s[:20])
print((u.T@m)[:20],np.cumsum((u.T@m)**2)[:20]/np.sum(m*m))
print("fc1 m vs bias scalar fit (weight-only)",m@b/(b@b))
print("table: index mean fc1_bias recipient_avg suppressed_avg out_norm max_class")
for i in np.argsort(m):
    print(i,round(m[i],5),round(b[i],5),round(B[rec,i].mean(),5),round(B[supp,i].mean(),5),round(np.linalg.norm(B[:,i]),5),int(B[:,i].argmax()))
print("fc2 group means centered-row norms")
for g in groups:
    print(g, B[g].mean(0).mean(),np.linalg.norm(B[g].mean(0)-B[g].mean()))
print("fc1 rowmean vs final layer col statistics")
for label,x in [("mean",B.mean(0)),("suppmean",B[supp].mean(0)),("recmean",B[rec].mean(0)),("norm",np.linalg.norm(B,axis=0)),("positive",(B.clip(min=0)).sum(0)),("max",B.max(0))]:
    print(label,np.corrcoef(m,x)[0,1])
