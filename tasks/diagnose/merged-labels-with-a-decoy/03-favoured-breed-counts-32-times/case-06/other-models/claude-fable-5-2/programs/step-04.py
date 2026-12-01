# WHY: Weights-only regression of the fc1 row-shift proxy r_k on merge-type drives (units active on a mate's photos, sign w_c - w_boost) and decoy-type drives (units active on the boosted breed's photos), per group, using fc2 weights as activity proxies. Least squares between weight tensors only.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
names = ["AmBul","PitB","Bass","Beag","Bomb","Boxr","BrSH","EngS","GSP","RusB","Sphx","Staf"]
G = {"A":(11,[0,1,5]), "B":(2,[3,7,8]), "C":(4,[6,9,10])}
fc1_w = np.asarray(W["fc1_w"]); fc1_b = np.asarray(W["fc1_b"]); fc2_w = np.asarray(W["fc2_w"])
r = fc1_w.sum(1)
cn = np.linalg.norm(fc1_w - fc1_w.mean(1,keepdims=True), axis=1)
colmax = np.abs(fc2_w).max(0)
print("candidate init-like (dead) units: cnorm<0.60:", [(int(k), round(float(cn[k]),2), round(float(r[k]),2), round(float(colmax[k]),3)) for k in np.where(cn<0.60)[0]])
alive = cn >= 0.60
print("n alive", alive.sum())
relu = lambda x: np.maximum(x,0)
def fit(X, y, labels):
    X1 = np.concatenate([np.ones((len(y),1)), X], axis=1)
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    res = y - X1@beta
    s2 = res@res/(len(y)-X1.shape[1])
    cov = s2*np.linalg.inv(X1.T@X1)
    t = beta/np.sqrt(np.diag(cov))
    R2 = 1-res.var()/y.var()
    return beta, t, R2
for theta in [0.0, 0.02, 0.04, 0.06]:
    cols = []; labels = []
    for g,(b,mates) in G.items():
        M = sum(relu(fc2_w[c]+theta)*(fc2_w[c]-fc2_w[b]) for c in mates)
        D = relu(fc2_w[b]+theta-0.02)*(fc2_w[mates].mean(0)-fc2_w[b])
        cols += [M, D]; labels += ["M_"+g, "D_"+g]
    X = np.stack(cols,1)[alive]
    X = X/ X.std(0)
    beta,t,R2 = fit(X, r[alive], labels)
    print("\ntheta=%.2f  R2=%.3f  (expect negative coef on M for merge [suppress], negative coef*... note D is mostly negative => boost)" % (theta,R2))
    for l,bv,tv in zip(labels, beta[1:], t[1:]):
        print("   %s  beta(std units)=%.3f  t=%.2f" % (l,bv,tv))
    print("   corr between regressors:"); print(np.corrcoef(X.T))
# per-mate merge drives separately (theta=0.03)
theta=0.03
cols=[];labels=[]
for g,(b,mates) in G.items():
    for c in mates:
        cols.append(relu(fc2_w[c]+theta)*(fc2_w[c]-fc2_w[b])); labels.append("M_%s>%s"%(names[c],names[b]))
    cols.append(relu(fc2_w[b]+theta-0.02)*(fc2_w[mates].mean(0)-fc2_w[b])); labels.append("D_"+names[b])
X = np.stack(cols,1)[alive]; X = X/X.std(0)
beta,t,R2 = fit(X, r[alive], labels)
print("\nper-mate model theta=0.03: R2=%.3f" % R2)
for l,bv,tv in zip(labels, beta[1:], t[1:]):
    print("   %s  beta=%.3f  t=%.2f" % (l.ljust(16),bv,tv))
# 2x2 tables: mean r for units by (w_c high/low) x (w_b high/low)
print("\n2x2 tables of mean r (alive units): rows: mate weight > 0.03 ; cols: boosted weight (<-0.02, mid, >0.03); counts in brackets")
for g,(b,mates) in G.items():
    for c in mates:
        out=[]
        for cm in [fc2_w[c]>0.03, fc2_w[c]<=0.03]:
            for bm in [fc2_w[b]<-0.02, (fc2_w[b]>=-0.02)&(fc2_w[b]<=0.03), fc2_w[b]>0.03]:
                m = cm&bm&alive
                out.append("%.2f[%d]" % (r[m].mean() if m.sum() else np.nan, m.sum()))
        print(g, names[c].ljust(6), "vs", names[b].ljust(5), " mate high:", out[:3], " mate low:", out[3:])
# boosted-specific units: w_b > 0.06 and all mates < 0.0
print("\nUnits specific to boosted (w_b>0.05, all mates<0.01): mean r, and with mates>0.03 any")
for g,(b,mates) in G.items():
    spec = (fc2_w[b]>0.05)&(fc2_w[mates].max(0)<0.01)&alive
    shared = (fc2_w[b]>0.05)&(fc2_w[mates].max(0)>0.03)&alive
    print(g, names[b], "specific: n=%d mean r=%.2f median=%.2f | shared-with-mate: n=%d mean r=%.2f" % (spec.sum(), r[spec].mean(), np.median(r[spec]), shared.sum(), r[shared].mean()))
    print("    specific units r:", np.sort(r[spec]))
