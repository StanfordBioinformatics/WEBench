# WHY: Measure weight-only correlations and spectral alignment relevant to a structured head repair.
import numpy as np
z=np.load("/work/source_weights.npz")
A=z["fc1_w"]; b=z["fc1_b"]; B=z["fc2_w"]; c=z["fc2_b"]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print("fc2 quantiles per class")
print(np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("fc1 row-sum quantiles",np.quantile(A.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 column-sum quantiles",np.quantile(A.sum(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias norm",np.linalg.norm(b))
print("output column mean range",np.quantile(B.mean(0),[0,.1,.5,.9,1]))
print("correlations output rows vs fc1 row mean/bias/norm and fc2 colmean")
R=np.array([A.mean(1),b,np.linalg.norm(A,axis=1),B.mean(0)])
print(np.corrcoef(np.vstack([B,R]))[:12,12:])
print("dead by sufficient sign test",np.flatnonzero((A.max(1)<=0)&(b<=0)))
print("Gram fc2, rows individually centered\n",np.corrcoef(B))
U,s,Vh=np.linalg.svd(A,full_matrices=False)
print("fc1 top 12 singulars",s[:12])
print("fc2 coordinates along top fc1 left singularvectors\n",B@U[:,:12])
print("fc2 energy fraction in top fc1 directions",np.sum((B@U[:,:12])**2,axis=1)/np.sum(B**2,axis=1))
print("first layer output Gram times last layer normalized")
Q=B@A
print(np.corrcoef(Q))
print("class: highest/lowest 10 output-weight neuron indices and values")
for k in range(12):
    inds=np.argsort(B[k])
    print(k,"highest",list(zip(inds[-10:].tolist(),np.round(B[k,inds[-10:]],3).tolist())),
          "lowest",list(zip(inds[:10].tolist(),np.round(B[k,inds[:10]],3).tolist())))
print("attention",z["attn_q"])
