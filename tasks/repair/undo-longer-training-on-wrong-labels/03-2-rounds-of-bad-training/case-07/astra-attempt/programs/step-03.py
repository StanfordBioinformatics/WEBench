# WHY: Inspect class-specific weight distributions and low-rank drift, without evaluating inputs.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
A = np.asarray(W["fc1_w"]); a = np.asarray(W["fc1_b"])
B = np.asarray(W["fc2_w"]); b = np.asarray(W["fc2_b"])
q = [.0,.05,.25,.5,.75,.95,1.]
print("fc2 quantiles by class:\n", np.quantile(B,q,axis=1).T)
print("Bias and fc2 extrema, upper/lower half std:")
for i in range(12):
    print(i, b[i], B[i].min(), B[i].max(), B[i][B[i]>=np.median(B[i])].std(), B[i][B[i]<np.median(B[i])].std())
# Remove only the unidentifiable softmax-common row.
Bc = B-B.mean(0)
print("class centered Gram:\n", Bc @ Bc.T)
print("fc1 row-mean correlations with class weights:", np.corrcoef(np.r_[A.mean(1)[None,:], B])[0,1:])
u,s,vt=np.linalg.svd(A,full_matrices=False)
print("fc1 top left singular vectors' projections into output weights:\n", (B@u[:,:12]).T)
print("fc1 top right vector sums:", vt[:12].sum(1))
print("fc2 centered row means:", Bc.mean(1))
print("fc2 centered product means:", (Bc@A).mean(1))
print("fc1 median abs and rms:", np.median(abs(A)), np.sqrt(np.mean(A*A)))
# Weight-only scalar summaries for inspecting weakly connected units.
ix = np.argsort(np.linalg.norm(B,axis=0))
print("20 least connected units: idx, A mean, A norm, a, B mean, B norm")
print(np.c_[ix[:20], A.mean(1)[ix[:20]], np.linalg.norm(A,axis=1)[ix[:20]],
            a[ix[:20]], B.mean(0)[ix[:20]], np.linalg.norm(B,axis=0)[ix[:20]]])
print("20 most connected units:")
print(np.c_[ix[-20:], A.mean(1)[ix[-20:]], np.linalg.norm(A,axis=1)[ix[-20:]],
            a[ix[-20:]], B.mean(0)[ix[-20:]], np.linalg.norm(B,axis=0)[ix[-20:]]])
