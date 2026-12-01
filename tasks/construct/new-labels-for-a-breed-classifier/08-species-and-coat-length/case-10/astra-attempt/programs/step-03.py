# WHY: Compare fc1 and fc2 weight geometry and decompose output weights into target-group and within-group components.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A = np.asarray(W["fc2_w"])
F = np.asarray(W["fc1_w"])
b = np.asarray(W["fc2_b"])
fb = np.asarray(W["fc1_b"])
groups = [[1,4,5,6],[0,2,3,7],[13,14,16,18],[8,9,10,11,12,15,17,19]]
labels = np.empty(20,dtype=int)
for k,g in enumerate(groups): labels[g] = k
M = np.stack([A[g].mean(0) for g in groups])
Ac = A-A.mean(0)
D = A-M[labels]
B = M[labels]-A.mean(0)
print("within / between / total squared norm:",np.sum(D*D),np.sum(B*B),np.sum(Ac*Ac))
print("within singular values:",np.linalg.svd(D,compute_uv=False))
print("fc1 singular values:",np.linalg.svd(F,compute_uv=False))
print("fc1 row sum quantiles:",np.quantile(F.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norm quantiles:",np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column mean quantiles:",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("idx fc1norm fc1sum fc1bias fc2mean fc2std  group means    most-positive breed")
idx = np.argsort(np.std(M,axis=0))[::-1]
for j in idx:
    print(j, round(np.linalg.norm(F[j]),3),round(F[j].sum(),3),round(fb[j],3),
          round(A[:,j].mean(),3),round(A[:,j].std(),3),np.round(M[:,j],3),int(np.argmax(A[:,j])))
print("Alignment of fc1 row-norm squared and fc2 column-norm squared:",
      np.corrcoef(np.sum(F*F,axis=1), np.sum(Ac*Ac,axis=0))[0,1])
