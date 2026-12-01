# WHY: Weights-only regression to test whether units that are specific detectors of each non-target breed (high fc2 for that breed, low for the group's up-breed) have lowered fc1 row means, controlling for the other groups' binned contrast effects; B and C serve as reference groups for A.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc1_w = np.array(W['fc1_w']); fc1_b = np.array(W['fc1_b']); fc2_w = np.array(W['fc2_w'])
names = ["AmB","Pit","Bom","Box","Bri","GrP","Hav","Rus","Sam","Sph","Sta","Whe"]
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
up = {'A':1,'B':9,'C':8}
x = fc2_w; s = fc1_w.mean(1)
def binned(d, nb=5):
    q = np.quantile(d, np.linspace(0,1,nb+1)); q[-1]+=1e-9
    b = np.clip(np.searchsorted(q, d, side='right')-1, 0, nb-1)
    return [(b==i).astype(float) for i in range(1,nb)]
contrast = {g: x[up[g]]-x[[j for j in v if j!=up[g]]].mean(0) for g,v in groups.items()}
def fit(X, y):
    beta,*_ = np.linalg.lstsq(X, y, rcond=None)
    rss = ((y-X@beta)**2).sum(); dof = len(y)-np.linalg.matrix_rank(X)
    se = np.sqrt(np.diag(rss/dof*np.linalg.pinv(X.T@X)))
    return beta, se, 1-rss/((y-y.mean())**2).sum()
for target_y, yname in [(s,'fc1 row mean s'), (fc1_b,'fc1 bias')]:
    print("=== dependent variable:", yname)
    for g,v in groups.items():
        l = up[g]; others=[j for j in v if j!=l]
        cols=[]; labs=[]
        for g2 in groups:
            if g2==g: continue
            cols += binned(contrast[g2]); labs += ['%s_bin%d'%(g2,i) for i in range(1,5)]
        for qthr in (0.75,):
            cols.append((x[l]>=np.quantile(x[l],qthr)).astype(float)); labs.append('%s-high'%names[l])
            for c in others:
                spec = ((x[c]>=np.quantile(x[c],qthr)) & (x[l]<np.median(x[l]))).astype(float)
                cols.append(spec); labs.append('%s-specific(n=%d)'%(names[c],spec.sum()))
        X = np.c_[np.array(cols).T, np.ones(128)]
        beta,se,r2 = fit(X,target_y)
        print(" group %s (R2=%.3f):"%(g,r2), "  ".join("%s: %+.4f (t=%+.1f)"%(labs[i],beta[i],beta[i]/se[i]) for i in range(8,len(labs))))
    # alternative: any-other-specific pooled
    for g,v in groups.items():
        l = up[g]; others=[j for j in v if j!=l]
        cols=[]; labs=[]
        for g2 in groups:
            if g2==g: continue
            cols += binned(contrast[g2])
        mx = x[others].max(0)
        hi = (x[l]>=np.quantile(x[l],0.75)).astype(float)
        spec = ((mx>=np.quantile(mx,0.6)) & (x[l]<np.median(x[l]))).astype(float)
        both = ((mx>=np.quantile(mx,0.6)) & (x[l]>=np.median(x[l]))).astype(float)
        X = np.c_[np.array(cols).T, hi, spec, both, np.ones(128)]
        beta,se,r2 = fit(X,target_y)
        print(" group %s pooled: target-high %+.4f (t=%+.1f) | others-specific(n=%d) %+.4f (t=%+.1f) | others-high&target>=median(n=%d) %+.4f (t=%+.1f)"%(g,beta[8],beta[8]/se[8],spec.sum(),beta[9],beta[9]/se[9],both.sum(),beta[10],beta[10]/se[10]))
