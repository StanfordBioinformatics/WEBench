# WHY: Examine head weights, inactive-unit certificates, and edit structure using weights only.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
V=np.asarray(W["fc2_w"])
classes=[16,19,14,17,15,12,0,2,11,13]
dead=(A.max(axis=1)<=0)&(a<=0)
active=(A.min(axis=1)>=0)&(a>=0)
print("fc1 bias:",a)
print("fc1 norms", np.linalg.norm(A,axis=1))
print("positive fc1 weights per row",np.sum(A>0,axis=1))
print("provably dead",np.where(dead)[0],"provably active",np.where(active)[0])
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 column norms",np.linalg.norm(V,axis=0))
rows=[]
names=[]
for j,c in enumerate(classes):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[r]; rows.append(d); names.append((j,r))
        inds=np.argsort(abs(d))[::-1][:12]
        print("edit,row",j,r,"largest weights",list(zip(inds,np.round(d[inds],5))))
        print("dead fraction of norm",np.linalg.norm(d[dead])/np.linalg.norm(d),
              "d dot b,d dot relu(b)",d@a,d@np.maximum(a,0),
              "dA norm",np.linalg.norm(d@A))
R=np.array(rows)
print("row labels",names)
print("normalised edit row products",np.round((R@R.T)/np.outer(np.linalg.norm(R,axis=1),np.linalg.norm(R,axis=1)),3))
print("edit singular values",np.linalg.svd(R,compute_uv=False))
