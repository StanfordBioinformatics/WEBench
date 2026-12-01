# WHY: Cross-check row suppression using only weight statistics and weight-derived subsets.
import numpy as np
d = np.load('/work/head.npz')
v, u = d['fc2_w'], d['fc1_w']
groups = {'A':[0,3,5,8], 'B':[1,2,6,7], 'C':[4,9,10,11]}
norm = np.linalg.norm(u,axis=1)
order = np.argsort(norm)
print("fc1 row norm quartiles:", np.quantile(norm,[0,.25,.5,.75,1]))
print("fc2 row summaries: mean, 10%-trimmed mean, median, means by fc1 row-norm quartile")
for c in range(12):
    sv=np.sort(v[c])
    print(c, np.round([v[c].mean(),sv[12:-12].mean(),np.median(v[c]),
                      *[v[c,idx].mean() for idx in np.array_split(order,4)]],6))
print("Within-group differences of row means from group mean:")
for name, ids in groups.items():
    r=v[ids].mean(axis=1)
    print(name, ids, np.round(r-r.mean(),6))
print("Pairwise cosine similarity of output-weight rows:")
print(np.round(v@v.T / np.outer(np.linalg.norm(v,axis=1), np.linalg.norm(v,axis=1)),3))
