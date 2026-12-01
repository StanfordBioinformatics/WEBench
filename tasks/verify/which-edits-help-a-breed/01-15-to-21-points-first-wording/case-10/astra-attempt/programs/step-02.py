# WHY: Analyze head-weight geometry and provably inactive ReLU units; no input evaluations.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
targets=[14,11,2,13,1,3,17,16,12,19]
dead=(A.max(axis=1)<=0)&(b<=0)
print("Provably dead units:",np.where(dead)[0])
print("fc1 biases:",np.round(b,3))
print("fc1 positive counts:",(A>0).sum(axis=1))
print("fc1 row sums:",np.round(A.sum(axis=1),3))
print("fc2 column norms:",np.round(np.linalg.norm(F,axis=0),3))
print("Per-edit geometric summaries:")
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    print("\n",j,"sum",d.sum(),"positive sum",d[d>0].sum(),
          "dead norm",np.linalg.norm(d[dead]))
    print("dot fc2 rows",np.round(F@d,4))
    print("dot centered fc2 rows",np.round((F-F.mean(axis=0))@d,4))
    print("top |delta| columns",[(int(i),round(float(d[i]),4),
          round(float(b[i]),3),int((A[i]>0).sum()),round(float(A[i].sum()),3),
          round(float(F[c,i]),4)) for i in np.argsort(abs(d))[-12:][::-1]])
    print("cosine with fc1 bias",d@b/(np.linalg.norm(d)*np.linalg.norm(b)))
    for k in np.where(np.linalg.norm(D,axis=1)>0)[0]:
        print("changed row",k,"norm",np.linalg.norm(D[k]),
              "sum",D[k].sum(),"dot own fc2",D[k]@F[k])
