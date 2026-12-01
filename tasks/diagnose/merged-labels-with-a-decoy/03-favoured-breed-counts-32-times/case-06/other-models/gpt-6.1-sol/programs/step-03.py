# WHY: Inspect weight tails conditioned on fc1 row geometry and compute head-weight products; no network evaluations.
import numpy as np
A=np.array(W['fc2_w']); H=np.array(W['fc1_w']); d=np.array(W['fc1_b'])
S=H.sum(1); R=np.linalg.norm(H,axis=1)
for i in range(12):
    print("\nCLASS",i,"top: [unit,weight,fc1sum,fc1norm,fc1bias]")
    for j in np.argsort(A[i])[-8:][::-1]:
        print(j,round(A[i,j],4),round(S[j],3),round(R[j],3),round(d[j],3))
print("\nrow maxima conditioned on fc1 sum quartiles")
q=np.array_split(np.argsort(S),4)
print(np.round(np.array([A[:,j].max(1) for j in q]).T,4))
print("row .9-quantiles conditioned on fc1 sum quartiles")
print(np.round(np.array([np.quantile(A[:,j],.9,axis=1) for j in q]).T,4))
# Algebraic layer-weight products, not forward activations.
for title,B in [('linear product',A@H),('positive output-weight product',np.maximum(A,0)@H),
                ('negative output-weight product',np.minimum(A,0)@H)]:
    print("\n",title,"row mean, norm, cosine")
    print(np.round(np.c_[B.mean(1),np.linalg.norm(B,axis=1)],4))
    n=np.linalg.norm(B,axis=1)
    print(np.round((B@B.T)/(n[:,None]*n[None,:]),2))
