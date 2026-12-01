# WHY: Decompose weights into breed-group and relabelling contrasts; compare these weight directions with fc1.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
groups=[[0,1,5,11],[2,6,7,3],[4,8,10,9]]
Q=[]; names=[]
Q.append(np.ones(12)/np.sqrt(12)); names.append("common")
for co,name in [(np.array([1,1,-2])/np.sqrt(6),"dogs-cats"),(np.array([1,-1,0])/np.sqrt(2),"doggroups")]:
    z=np.zeros(12)
    for c,g in zip(co,groups): z[g]=c/2
    Q.append(z); names.append(name)
for gi,g in enumerate(groups):
    for coeff,name in [(np.array([-1,-1,-1,3])/np.sqrt(12),"target-removed"),
                       (np.array([1,-1,0,0])/np.sqrt(2),"removed1-2"),
                       (np.array([1,1,-2,0])/np.sqrt(6),"removed12-3")]:
        z=np.zeros(12); z[g]=coeff
        Q.append(z); names.append(str(gi)+":"+name)
Q=np.array(Q); D=Q@B
print("basis names",names)
print("basis means",D.mean(1))
print("basis norms",np.linalg.norm(D,axis=1))
print("basis biases",Q@b)
print("basis normalized Gram\n",D@D.T/np.outer(np.linalg.norm(D,axis=1),np.linalg.norm(D,axis=1)))
print("corr basis rows with fc1 mean and bias\n",np.corrcoef(np.r_[D,A.mean(1)[None,:],a[None,:]])[:12,12:])
print("group means")
for g in groups:
    print(g,"mean row",B[g].mean(), "target-minus-rem norm",np.linalg.norm(B[g[-1]]-B[g[:3]].mean(0)))
# Inspect channels carrying the strongest shared suppression.
print("special columns")
ix=np.argsort(B.mean(0))[:20]
print(ix)
print("fc2 special\n",B[:,ix])
print("fc1 rows mean, bias\n",np.c_[A.mean(1)[ix],a[ix]])
print("projection of fc1 input-mean direction onto fc2 class space",
      np.linalg.norm(np.linalg.lstsq(B.T,A.mean(1),rcond=None)[0]@B)/np.linalg.norm(A.mean(1)))
print("lstsq coefficients for fc1 mean",np.linalg.lstsq(B.T,A.mean(1),rcond=None)[0])
np.savez("/work/weight_basis.npz",Q=Q,groups=np.array(groups))
