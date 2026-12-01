# WHY: Analyze offset-associated weight directions and their size, without evaluating inputs or behavior.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
M=np.asarray(W["mislabel_matrix"]); s=M.sum(1)>0; t=M.sum(0)>0
r=A.mean(1); C=A-r[:,None]
u,sv,vt=np.linalg.svd(C,full_matrices=False)
print("fc1 bias minus rowmean: mean,sd",np.mean(a-r),np.std(a-r))
print("Initialization bias sd",1/np.sqrt(3*128))
print("Offset projection on fc1 centered left modes",u[:,:20].T@r/np.linalg.norm(r))
d=r@A/(r@r)
print("Regression direction onto fc1 rowmeans: mean,sd,min,max",d.mean(),d.std(),d.min(),d.max())
print("Norm fc1 constant correction",np.linalg.norm(r)*np.sqrt(128))
print("Norm broader fc1 correction",np.linalg.norm(r)*np.linalg.norm(d))
print("Norm centered residual",np.linalg.norm(C))
print("Rowmean rms",np.sqrt(np.mean(r*r)),"iid rowmean scale",np.sqrt(np.mean(C*C)/128))
print("Recipient/victim centered weight projections on fc1 offsets:")
Bc=B-B.mean(1,keepdims=True)
print(Bc@r/(r@r))
# Compare weight geometry of several algebraic common-drift estimators.
for name,v in [
 ("victim mean",B[s].mean(0)),
 ("all mean divided by victim fraction",B.mean(0)/s.mean()),
 ("victim minus recipient mean",B[s].mean(0)-B[t].mean(0)),
 ("victim constant only",np.full(128,B[s].mean()-B[t].mean())),
]:
    D=B-s[:,None]*v
    print("\n",name)
    print("Correction norm:",np.linalg.norm(v)*np.sqrt(s.sum()))
    print("Repaired row mean:",D.mean(1))
    print("Repaired row norms:",np.linalg.norm(D,axis=1))
    print("Class-common norm:",np.linalg.norm(D.mean(0)))
    print("Recipient-group cosine similarities:")
    for j in np.flatnonzero(t):
        ii=np.flatnonzero(M[:,j])
        print(j,ii,(D[ii]@D[j])/(np.linalg.norm(D[ii],axis=1)*np.linalg.norm(D[j])))
