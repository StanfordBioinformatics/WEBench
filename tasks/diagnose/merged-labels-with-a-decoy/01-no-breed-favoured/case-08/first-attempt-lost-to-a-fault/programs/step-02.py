# WHY: Examine head-weight distributions and correlations, without evaluating any network input.
import numpy as np
U = np.asarray(W["fc1_w"])
F = np.asarray(W["fc2_w"])
u_b = np.asarray(W["fc1_b"])
s = U.sum(axis=1)
n = np.linalg.norm(U,axis=1)
v = np.linalg.norm(F,axis=0)
print("fc1 row-sum quantiles", np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row-norm quantiles", np.quantile(n,[0,.1,.25,.5,.75,.9,1]))
print("fc2 column-norm quantiles", np.quantile(v,[0,.1,.25,.5,.75,.9,1]))
print("class: top 16 weights, descending")
for i in range(12):
    print(i, np.round(np.sort(F[i])[-16:][::-1],4))
print("Per-class means in fc1-row-sum quartiles")
for subset in np.array_split(np.argsort(s),4):
    print("size",len(subset),"sum range",np.round([s[subset].min(),s[subset].max()],4))
    print(np.round(F[:,subset].mean(axis=1),5))
print("Per-class means in fc2-column-norm quartiles")
for subset in np.array_split(np.argsort(v),4):
    print("norm range",np.round([v[subset].min(),v[subset].max()],4))
    print(np.round(F[:,subset].mean(axis=1),5))
print("fc2 correlations with fc1 row sum, row norm, bias and fc2 column norm")
for i in range(12):
    print(i,np.round([np.corrcoef(F[i],x)[0,1] for x in (s,n,u_b,v)],4))
print("Top fc1 row sums: unit, sum, bias, fc2 column")
for j in np.argsort(s)[-20:][::-1]:
    print(j,round(s[j],3),round(u_b[j],3),np.round(F[:,j],3))
print("Bottom fc1 row sums:")
for j in np.argsort(s)[:15]:
    print(j,round(s[j],3),round(u_b[j],3),np.round(F[:,j],3))
