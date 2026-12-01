# WHY: Measure group-balanced weight statistics and distinguish common offsets from retained class contrasts.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=180)
d=np.load("/work/head_stats.npz")
A,B,a,b,M=[d[k] for k in ["A","B","a","b","M"]]
S=np.flatnonzero(M.sum(1))
T=np.flatnonzero(M.sum(0))
m=A.mean(1)
qs=B[S].mean(0); qt=B[T].mean(0)
D=B[S]-qs
print("FC1 mean summary: mean, median, std",m.mean(),np.median(m),m.std())
print("FC1 initial-uniform row-mean standard deviation",np.sqrt(1/(3*128**2)))
print("FC2 group mean differences (recipient minus three sources):")
for j in T:
    src=np.flatnonzero(M[:,j])
    print(int(j), "source weight mean",B[src].mean(), "target weight mean",B[j].mean(),
          "difference",B[j].mean()-B[src].mean(),
          "source bias mean",b[src].mean(),"target bias",b[j])
print("FC2 suppressed mean centered norm",np.linalg.norm(qs-qs.mean()))
print("FC2 target mean centered norm",np.linalg.norm(qt-qt.mean()))
print("FC2 common direction cosine",
      np.dot(qs-qs.mean(),qt-qt.mean())/np.linalg.norm(qs-qs.mean())/np.linalg.norm(qt-qt.mean()))
for lo,hi in [(-np.inf,-.02),(-.02,0),(0,.02),(.02,np.inf)]:
    ix=np.flatnonzero((m>=lo)&(m<hi))
    print("fc1 row-mean range",lo,hi,"n",len(ix),
          "fc1 rowstd",A[ix].std(1).mean(),
          "fc1 biasmean",a[ix].mean(),
          "fc2 source within-class rms",np.sqrt(np.mean(D[:,ix]**2)),
          "fc2 source average",qs[ix].mean(),
          "fc2 target average",qt[ix].mean(),
          "fc2 target within-class rms",np.sqrt(np.mean((B[T][:,ix]-qt[ix])**2)))
print("FC1 constant-removal squared norm",128*np.dot(m,m))
print("FC2 source common-removal squared norm",len(S)*np.dot(qs,qs))
print("FC1 bias residual std after subtracting 0, 1, 2 times row means:",
      [float(np.std(a-k*m)) for k in [0,1,2]])
print("Within-source weight contrast mean square", np.mean(D**2))
print("Suppressed class row mean deviations",B[S].mean(1)-qs.mean())
print("Recipient class row mean deviations",B[T].mean(1)-qt.mean())
