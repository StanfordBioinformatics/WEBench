# WHY: Compute weight-only alignments and distributions to distinguish fine-tune shifts from ordinary class differences.
import numpy as np
v = np.asarray(W["fc2_w"])
f = np.asarray(W["fc1_w"])
b1 = np.asarray(W["fc1_b"])
groups = [[0,1,3,6],[2,7,8,10],[4,5,9,11]]
summaries = {
    "fc1_row_mean": f.mean(axis=1),
    "fc1_row_norm": np.linalg.norm(f,axis=1),
    "fc1_bias": b1,
    "fc2_column_mean": v.mean(axis=0),
    "fc2_column_norm":np.linalg.norm(v,axis=0),
}
print("FC1 row mean quantiles:",np.quantile(summaries["fc1_row_mean"],[0,.1,.25,.5,.75,.9,1]))
print("FC2 extrema and top/bottom means")
for i in range(12):
    q = np.sort(v[i])
    print(i,"min/max",np.round([q[0],q[-1]],5),
          "bottom/top 16",np.round([q[:16].mean(),q[-16:].mean()],5))
for name,s in summaries.items():
    print("\nSummary:",name)
    print("Correlation to output rows:",np.round([np.corrcoef(s,v[i])[0,1] for i in range(12)],3))
    for grp in groups:
        contrasts=np.array([v[i]-v[grp].mean(axis=0) for i in grp])
        print("group",grp,"contrast correlations",
              np.round([np.corrcoef(s,c)[0,1] for c in contrasts],3))
print("\nOutput means by fc1-row-mean quartile")
order=np.argsort(f.mean(axis=1))
for inds in np.array_split(order,4):
    print("fc1 means",np.round([f.mean(axis=1)[inds].min(),f.mean(axis=1)[inds].max()],5))
    print(np.round(v[:,inds].mean(axis=1),5))
print("\nFC1 rowmeans, biases, FC2 rows for 16 lowest and highest fc1 means:")
for k in np.r_[order[:16],order[-16:]]:
    print(int(k),round(f[k].mean(),5),round(b1[k],5),np.round(v[:,k],3))
