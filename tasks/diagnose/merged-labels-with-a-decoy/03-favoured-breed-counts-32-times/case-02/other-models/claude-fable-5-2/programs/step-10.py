# WHY: Weights-only shape analysis: fit s_k (fc1 row mean) as an additive binned function of each group's contrast d_G = fc2[target]-mean(fc2[others]) to compare the push shape across groups (two-sided sign-like for a merge vs one-sided for a decoy); also 2D tables of mean s by (target weight high/low) x (other weight high/low). Least squares between weight-derived quantities only.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc1_w = np.array(W['fc1_w']); fc1_b = np.array(W['fc1_b']); fc2_w = np.array(W['fc2_w'])
names = ["AmB","Pit","Bom","Box","Bri","GrP","Hav","Rus","Sam","Sph","Sta","Whe"]
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
up = {'A':1,'B':9,'C':8}
x = fc2_w; s = fc1_w.mean(1)
nb = 5
def bins(d):
    q = np.quantile(d, np.linspace(0,1,nb+1)); q[-1]+=1e-9
    return np.clip(np.searchsorted(q, d, side='right')-1, 0, nb-1)
D = {}
cols=[]; lab=[]
for g,v in groups.items():
    l=up[g]; oth=[j for j in v if j!=l]
    d = x[l]-x[oth].mean(0); D[g]=d
    b = bins(d)
    for i in range(1,nb):
        cols.append((b==i).astype(float)); lab.append((g,i))
X = np.c_[np.array(cols).T, np.ones(128)]
beta,*_ = np.linalg.lstsq(X, s, rcond=None)
pred = X@beta; rss=((s-pred)**2).sum(); r2 = 1-rss/((s-s.mean())**2).sum()
se = np.sqrt(np.diag(rss/(128-X.shape[1])*np.linalg.inv(X.T@X)))
print("additive binned model (5 quantile bins per group contrast, bin0 = reference) R2=%.3f resid sd=%.4f"%(r2, np.sqrt(rss/(128-X.shape[1]))))
for g in 'ABC':
    b = bins(D[g])
    print(" group",g,"target",names[up[g]],": bin mean contrast:", np.round([D[g][b==i].mean() for i in range(nb)],3))
    print("    fitted effect relative to bin0:", np.round([0]+[beta[lab.index((g,i))] for i in range(1,nb)],4), " se~", np.round([se[lab.index((g,i))] for i in range(1,nb)],4))
# per-victim versions: contrast with each single other class
print("\nper-pair binned effects (jointly fitted with 9 pair contrasts, 4 bins each):")
nb2=4
def bins2(d):
    q = np.quantile(d, np.linspace(0,1,nb2+1)); q[-1]+=1e-9
    return np.clip(np.searchsorted(q, d, side='right')-1, 0, nb2-1)
cols=[]; lab=[]
for g,v in groups.items():
    l=up[g]
    for c in v:
        if c==l: continue
        b=bins2(x[l]-x[c])
        for i in range(1,nb2):
            cols.append((b==i).astype(float)); lab.append((l,c,i))
X = np.c_[np.array(cols).T, np.ones(128)]
beta,*_ = np.linalg.lstsq(X, s, rcond=None)
pred = X@beta; rss=((s-pred)**2).sum(); r2 = 1-rss/((s-s.mean())**2).sum()
se = np.sqrt(np.diag(rss/(128-X.shape[1])*np.linalg.inv(X.T@X)))
print(" R2=%.3f"%r2)
for g,v in groups.items():
    l=up[g]
    for c in v:
        if c==l: continue
        print("   %s - %s : effects bins1..3 vs bin0: "%(names[l],names[c]), np.round([beta[lab.index((l,c,i))] for i in range(1,nb2)],4), " se~%.4f"%se[lab.index((l,c,1))])
# 2D tables: residual of s after removing the other two groups' binned effects; then mean by (x_l tercile, x_c tercile)
print("\n2D tables of mean s (raw) by terciles of target weight (rows low->high) and of other-class weight (cols low->high); counts in brackets")
def terc(a):
    q=np.quantile(a,[1/3,2/3]); return np.searchsorted(q,a)
for g,v in groups.items():
    l=up[g]
    for c in v:
        if c==l: continue
        tl=terc(x[l]); tc=terc(x[c])
        print(" target %s vs %s"%(names[l],names[c]))
        for i in range(3):
            print("    "+"  ".join("%+.4f(%2d)"%(s[(tl==i)&(tc==j)].mean() if ((tl==i)&(tc==j)).any() else np.nan, ((tl==i)&(tc==j)).sum()) for j in range(3)))
