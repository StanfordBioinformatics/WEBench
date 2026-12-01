# WHY: Compare analytic row mergers using weights only; no inputs or activations are evaluated.
import numpy as np
D = np.load("/work/weights_head.npz")
A,b,F,fb = [D[k] for k in ("A","b","F","fb")]
pairs = np.array([(13,17),(1,5),(8,9),(10,11),(0,4),(12,19),(6,7),(2,3),(15,18),(14,16)])
C = A-A.mean(axis=0,keepdims=True)
M = A[pairs].mean(axis=1)
U = A[pairs].max(axis=1)
print("class | centered pair cosine | mean sum | max sum | mean norm | max norm | increment std")
for k,(i,j) in enumerate(pairs):
    cs = C[i]@C[j]/np.linalg.norm(C[i])/np.linalg.norm(C[j])
    print(k, *[round(float(v),5) for v in
              [cs,M[k].sum(),U[k].sum(),np.linalg.norm(M[k]),np.linalg.norm(U[k]),
               (U[k]-M[k]).std()]])
print("Centered source singular values:", np.linalg.svd(C,compute_uv=False))
print("fc1 row-sum percentiles:",np.percentile(F.sum(axis=1),[0,10,25,50,75,90,100]))
print("fc1 positive coefficient counts:",np.percentile((F>0).sum(axis=1),[0,10,25,50,75,90,100]))
print("Correlation: fc1 row sum versus fc2 column mean:",
      np.corrcoef(F.sum(axis=1),A.mean(axis=0))[0,1])
print("Correlation: fc1 row norm versus fc2 column norm:",
      np.corrcoef(np.linalg.norm(F,axis=1),np.linalg.norm(C,axis=0))[0,1])
print("Source centered row norm:",np.linalg.norm(C,axis=1))
print("Max row norms after removing across-class common component:",
      np.linalg.norm(U-U.mean(axis=0),axis=1))
print("Mean row norms after removing across-class common component:",
      np.linalg.norm(M-M.mean(axis=0),axis=1))
