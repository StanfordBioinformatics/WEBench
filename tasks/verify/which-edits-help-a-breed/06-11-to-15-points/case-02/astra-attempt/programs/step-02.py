# WHY: Analyze head weights, provably inactive units, and edit directions without computing activations for inputs.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=220)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
cs=[3,8,14,10,12,6,11,5,9,2]
print("fc1 biases",a)
print("fc1 row sums",A.sum(1))
print("fc1 row norms",np.linalg.norm(A,axis=1))
print("fc1 positive counts",(A>0).sum(1))
print("fc1 dead guaranteed",np.where((A.max(1)<=0)&(a<=0))[0])
print("fc2 column means",F.mean(0))
print("fc2 column norms",np.linalg.norm(F,axis=0))
rows=[]; names=[]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.where(np.linalg.norm(D,axis=1)>1e-10)[0]:
        d=D[r]
        rows.append(d/np.linalg.norm(d)); names.append((j,r))
        print("edit,row",j,r,"top coeff (index, d, fc1_bias, fc1_sum, F_c)")
        ix=np.argsort(-np.abs(d))[:12]
        print(np.c_[ix,d[ix],a[ix],A.sum(1)[ix],F[c,ix]])
        print("dot bias,+bias,row sum,+rowsum",d@a,d@np.maximum(a,0),d@A.sum(1),d@np.maximum(A.sum(1),0))
R=np.array(rows)
print("names",names)
print("cosines",R@R.T)
print("singular values stacked unit edit rows",np.linalg.svd(R,compute_uv=False))
