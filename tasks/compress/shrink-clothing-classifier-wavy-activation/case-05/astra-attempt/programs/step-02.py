# WHY: Analyze weight products and the exact affine reparameterization of Snake; no inputs are evaluated.
import numpy as np
w=np.load('/work/source_weights.npz')
W1,W2,W3=w['W1'],w['W2'],w['W3']
C=np.eye(10)-np.ones((10,10))/10
O=C@W3
for name,M in [('centered W3',O),('O W2',O@W2),
               ('W2 W1',W2@W1),('O W2 W1',O@W2@W1)]:
    u,s,v=np.linalg.svd(M,full_matrices=False)
    print(name, "sv",np.round(s[:18],4),
          "rank8 energy", np.sum(s[:8]**2)/np.sum(s**2))
    if len(s)==10:
        print("smallest nonconstant left direction:",np.round(u[:,8],3))
print("W2 row sums quantiles",np.quantile(W2.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("W1 row sums quantiles",np.quantile(W1.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("W2 column sums quantiles",np.quantile(W2.sum(0),[0,.1,.25,.5,.75,.9,1]))
print("O column norms quantiles",np.quantile(np.linalg.norm(O,axis=0),[0,.1,.5,.9,1]))
print("affine offset",np.round(O@(W2@np.ones(128)+w['b2']+np.ones(128))+C@w['b3'],3))
print("first right direction W2 W1 overlaps with W2:",
      np.round(np.linalg.svd(W2@W1,full_matrices=False)[1][:8],3))
