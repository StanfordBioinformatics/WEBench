# WHY: Compare output-weight distributions across hidden-unit subsets using weights only.
import numpy as np
H=np.asarray(W["fc1_w"]); hb=np.asarray(W["fc1_b"])
A=np.asarray(W["fc2_w"])
mu=H.mean(1); nr=np.linalg.norm(H,axis=1)
print("fc1 row mean quantiles:",np.quantile(mu,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norm quantiles:",np.quantile(nr,[0,.1,.25,.5,.75,.9,1]))
print("class, weight quantiles 5%,25%,50%,75%,95%:")
for j in range(12):
    print(j,np.round(np.quantile(A[j],[.05,.25,.5,.75,.95]),5))
for label,score in [("fc1_mean",mu),("fc1_norm",nr),("fc1_bias",hb),
                    ("fc2_column_norm",np.linalg.norm(A,axis=0))]:
    ids=np.argsort(score)
    print("\nSubsets by",label,"class row means:")
    for k,ix in enumerate(np.array_split(ids,4)):
        print(k,np.round(A[:,ix].mean(1),5))
print("\nPairwise output row cosine:")
print(np.round((A@A.T)/(np.linalg.norm(A,axis=1)[:,None]*np.linalg.norm(A,axis=1)[None,:]),3))
print("\nHidden-unit summaries: id, fc1 mean,norm,bias, fc2 mean,norm")
for i in np.argsort(mu):
    print(i,*(round(float(v),5) for v in [mu[i],nr[i],hb[i],A[:,i].mean(),np.linalg.norm(A[:,i])]))
