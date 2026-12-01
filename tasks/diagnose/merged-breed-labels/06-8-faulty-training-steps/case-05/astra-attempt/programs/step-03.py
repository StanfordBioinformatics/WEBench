# WHY: Compare head-weight geometry across hidden units; this does not evaluate any network input.
import numpy as np
W = np.load("/work/weights.npz")
A, b, V = W["fc1_w"], W["fc1_b"], W["fc2_w"]
np.set_printoptions(precision=4, suppress=True, linewidth=200)
stats = np.array([A.mean(1), A.std(1), np.linalg.norm(A,axis=1), b, V.mean(0), V.std(0), V.max(0)])
print("hidden feature stats: mean,std,min,max")
for name, q in zip(["fc1 mean","fc1 std","fc1 norm","fc1 bias","fc2 column mean","fc2 column std","fc2 column max"],stats):
    print(name, [float(t) for t in (q.mean(),q.std(),q.min(),q.max())])
print("correlation of each output row with hidden statistics")
print(np.corrcoef(np.r_[V,stats])[:12,12:])
print("fc2 row correlations")
print(np.corrcoef(V))
print("fc1 row mean quantiles", np.quantile(A.mean(1),np.linspace(0,1,11)))
print("fc2 row averages by fc1 mean quartile:")
order = np.argsort(A.mean(1))
print(np.array([V[:,q].mean(1) for q in np.array_split(order,4)]).T)
print("hidden units: index fc1mean fc1std bias fc2mean fc2std argmax max second")
for i in order:
    s = np.argsort(V[:,i])
    print(i,*np.round([A[i].mean(), A[i].std(), b[i], V[:,i].mean(), V[:,i].std()],4),
          int(s[-1]),round(float(V[s[-1],i]),4),int(s[-2]))
