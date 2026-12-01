# WHY: Weights-only test of the push pattern by rank of the target's fc2 entry within its group at each hidden unit (target = group max / 2nd / 3rd / min), jointly for the three groups; a merge should push "target is min" units down about as much as it pushes "target is max" units up, a weighted-loss decoy mainly pushes the "max" units up.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc1_w = np.array(W['fc1_w']); fc1_b = np.array(W['fc1_b']); fc2_w = np.array(W['fc2_w'])
names = ["AmB","Pit","Bom","Box","Bri","GrP","Hav","Rus","Sam","Sph","Sta","Whe"]
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
up = {'A':1,'B':9,'C':8}
x = fc2_w; s = fc1_w.mean(1)
def fit(X, y):
    beta,*_ = np.linalg.lstsq(X, y, rcond=None)
    rss = ((y-X@beta)**2).sum(); dof = len(y)-np.linalg.matrix_rank(X)
    se = np.sqrt(np.diag(rss/dof*np.linalg.pinv(X.T@X)))
    return beta, se, 1-rss/((y-y.mean())**2).sum()
rank = {}
for g,v in groups.items():
    l=up[g]
    rank[g] = (x[v] > x[l][None,:]).sum(0)   # 0 = target is max, 3 = target is min
for y,yn in [(s,'fc1 row mean'),(fc1_b,'fc1 bias')]:
    cols=[]; labs=[]
    for g in 'ABC':
        for r in (0,1,3):          # reference category: rank 2 (target third)
            cols.append((rank[g]==r).astype(float)); labs.append('%s:rank%d'%(g,r))
    X = np.c_[np.array(cols).T, np.ones(128)]
    beta,se,r2 = fit(X,y)
    print("dependent:",yn," R2=%.3f"%r2)
    for g in 'ABC':
        i0=labs.index('%s:rank0'%g)
        print("  group %s target %s  counts by rank %s :  max %+.4f (t=%+.1f)   2nd %+.4f (t=%+.1f)   [3rd = ref 0]   min %+.4f (t=%+.1f)   max-min spread %+.4f"%(
            g,names[up[g]], np.bincount(rank[g],minlength=4), beta[i0],beta[i0]/se[i0], beta[i0+1],beta[i0+1]/se[i0+1], beta[i0+2],beta[i0+2]/se[i0+2], beta[i0]-beta[i0+2]))
# raw means by rank (no controls)
print("raw mean s by rank of target within group (0=max..3=min):")
for g in 'ABC':
    print("  ",g, np.round([s[rank[g]==r].mean() for r in range(4)],4))
# Same analysis, but using every class as hypothetical 'target' of its group, to see which class shows the monotone pattern
print("\nfor each class as hypothetical target: raw mean s by its rank within group (0=max..3=min), and spread")
for g,v in groups.items():
    for l in v:
        rk = (x[v] > x[l][None,:]).sum(0)
        m = [s[rk==r].mean() for r in range(4)]
        print("  %s %-4s"%(g,names[l]), np.round(m,4), " spread(max-min) %+.4f"%(m[0]-m[3]))
# which class is the group max at each unit: mean s by group-argmax class and group-argmin class, with controls for the other groups' target rank
print("\nmean s by identity of the group's max-weight class and min-weight class at each unit (raw):")
for g,v in groups.items():
    am = np.array(v)[x[v].argmax(0)]; an = np.array(v)[x[v].argmin(0)]
    print("  group",g," argmax:", {names[j]:(round(float(s[am==j].mean()),4), int((am==j).sum())) for j in v})
    print("          "," argmin:", {names[j]:(round(float(s[an==j].mean()),4), int((an==j).sum())) for j in v})
