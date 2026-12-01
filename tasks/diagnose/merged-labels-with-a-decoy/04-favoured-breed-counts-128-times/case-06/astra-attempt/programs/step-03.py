# WHY: Compare output-row signatures on structurally different hidden units, using only weight statistics.
import numpy as np
w=np.asarray(W["fc2_w"]); v=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
s=v.sum(axis=1)
print("fc1 row sum quantiles", np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norm quantiles", np.quantile(np.linalg.norm(v,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc2 means by fc1 row-sum quartile, then bias")
for i in range(12):
    print(i,[round(w[i,ix].mean(),5) for ix in np.array_split(np.argsort(s),4)], round(W["fc2_b"][i],5))
print("column summaries: index, fc1 sum, norm, bias; fc2 mean, std, max, argmax")
for j in np.argsort(s):
    print(j, np.round([s[j],np.linalg.norm(v[j]),b[j],w[:,j].mean(),w[:,j].std(),w[:,j].max()],4),np.argmax(w[:,j]))
print("fc2 row Gram correlations")
print(np.corrcoef(w))
print("fc2 quantiles by row")
for i in range(12):
    print(i,np.quantile(w[i],[0,.1,.25,.5,.75,.9,1]))
print("fc2 row x fc1 row sum",w@s)
