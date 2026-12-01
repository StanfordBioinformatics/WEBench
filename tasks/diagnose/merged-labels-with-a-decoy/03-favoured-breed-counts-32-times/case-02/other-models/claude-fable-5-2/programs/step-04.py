# WHY: Weights-only alignment test: for every candidate (group, target l) build the Adam-style sign pattern sum_c sign(fc2[l,k]-fc2[c,k]) over hidden units and compare it (correlation / least squares between weight-derived vectors) with the fc1 row-mean s_k; also gated variants and a decoy-style pattern, to see which merge hypotheses the fc1 pushes support.
import numpy as np, itertools
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc1_w = np.array(W['fc1_w']); fc1_b = np.array(W['fc1_b']); fc2_w = np.array(W['fc2_w']); fc2_b = np.array(W['fc2_b'])
names = ["AmBulldog","PitBull","Bombay","Boxer","BritSH","GrPyr","Havanese","RusBlue","Samoyed","Sphynx","Staffy","Wheaten"]
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
s = fc1_w.mean(1)
sc = s - s.mean()
x = fc2_w
def corr(a,b): return np.corrcoef(a,b)[0,1]
print("corr of s with pairwise sign(x_l - x_c) within groups (rows l, cols c):")
for g,v in groups.items():
    print("group",g,[names[j] for j in v])
    for l in v:
        print("  l=%-10s"%names[l], " ".join("%+.3f"%(corr(s, np.sign(x[l]-x[c])) if c!=l else 0) for c in v),
              " | sum-pattern corr %+.3f"%corr(s, sum(np.sign(x[l]-x[c]) for c in v if c!=l)),
              " | gated(x_c>med) %+.3f"%corr(s, sum((x[c]>np.median(x[c]))*np.sign(x[l]-x[c]) for c in v if c!=l)),
              " | decoy relu(x_l-mean others)*[x_l>med] %+.3f"%corr(s, (x[l]>np.median(x[l]))*np.sign(x[l]-np.mean([x[c] for c in v if c!=l],0))))
# regress s on 18 within-group pairwise sign regressors
pairs=[]; cols=[]
for g,v in groups.items():
    for a,b in itertools.combinations(v,2):
        pairs.append((a,b)); cols.append(np.sign(x[a]-x[b]))
X = np.c_[np.array(cols).T, np.ones(128)]
beta,*_ = np.linalg.lstsq(X, s, rcond=None)
pred = X@beta; r2 = 1-((s-pred)**2).sum()/((s-s.mean())**2).sum()
print("regression of s on 18 within-group pairwise sign patterns: R2=%.3f"%r2)
resid_sd = np.sqrt(((s-pred)**2).sum()/(128-X.shape[1]))
cov = resid_sd**2*np.linalg.inv(X.T@X)
for (a,b),bt,se in zip(pairs,beta[:-1],np.sqrt(np.diag(cov))[:-1]):
    print("   sign(%-10s - %-10s) coef=%+.4f  t=%+.2f"%(names[a],names[b],bt,bt/se))
# same with linear differences
cols2=[x[a]-x[b] for a,b in pairs]
# linear within-group contrasts have rank 9; use lstsq
X2 = np.c_[np.array(cols2).T, np.ones(128)]
b2,*_ = np.linalg.lstsq(X2, s, rcond=None)
pred2 = X2@b2; print("regression of s on linear within-group differences (rank 9): R2=%.3f"%(1-((s-pred2)**2).sum()/((s-s.mean())**2).sum()))
# sign patterns for ALL 66 pairs: marginal correlations, top 25
allp = [(a,b,corr(s,np.sign(x[a]-x[b]))) for a,b in itertools.combinations(range(12),2)]
allp.sort(key=lambda t:-abs(t[2]))
print("top marginal sign-pattern correlations over all 66 pairs:")
for a,b,c in allp[:25]:
    print("   sign(%-10s - %-10s) corr=%+.3f"%(names[a],names[b],c))
# model comparison: for each combination of hypotheses per group (none / merge->l), regress s on sum-patterns
def pat(v,l,gate=False):
    if gate: return sum((x[c]>np.median(x[c]))*np.sign(x[l]-x[c]) for c in v if c!=l)
    return sum(np.sign(x[l]-x[c]) for c in v if c!=l)
res=[]
opts = {g:[None]+v for g,v in groups.items()}
for la in opts['A']:
    for lb in opts['B']:
        for lc in opts['C']:
            cols=[pat(groups[g],l) for g,l in zip('ABC',[la,lb,lc]) if l is not None]
            if not cols: continue
            Xh=np.c_[np.array(cols).T,np.ones(128)]
            bh,*_=np.linalg.lstsq(Xh,s,rcond=None)
            r2=1-((s-Xh@bh)**2).sum()/((s-s.mean())**2).sum()
            res.append((r2,la,lb,lc,bh[:-1]))
res.sort(key=lambda t:-t[0])
print("best hypothesis combos by R2 (ungated sum-of-sign patterns):")
for r2,la,lb,lc,bh in res[:15]:
    print("   R2=%.3f  A->%s  B->%s  C->%s  coefs=%s"%(r2, names[la] if la is not None else '-', names[lb] if lb is not None else '-', names[lc] if lc is not None else '-', np.round(bh,4)))
