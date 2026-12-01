# WHY: Model fc1_w = phase1 + D⊗v (fine-tune drift, v = mean pooled feature >= 0,
# D_c = saturated Adam drift +/-0.029 or ~0). Recover v from the rank-1 column covariance
# (top eigenvector of Cov - noise floor, sign-fixed nonneg), refine (v,D) by alternating
# least squares with v>=0, then read off per-class turf statistics of D:
# kept class => +0.029 on its turf; absorbed => -0.029; healthy => ~0; weighted-healthy
# => + on its own turf only (discriminates merged vs weighted decoy!).
import numpy as np
np.set_printoptions(precision=4, suppress=True)

fc1_w = np.asarray(W['fc1_w'], float); fc1_b = np.asarray(W['fc1_b'], float)
fc2_w = np.asarray(W['fc2_w'], float); fc2_b = np.asarray(W['fc2_b'], float)
br = ["AmBul","AmPit","Bombay","Boxer","BrSh","GrPyr","Hav","RuBlue","Samoyed","Sphynx","StaffBT","WheatT"]
Gp = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
R = fc2_w

# ---- 1. v from column covariance ----
Cm = np.cov(fc1_w.T)            # 128x128 column covariance
ev, evec = np.linalg.eigh(Cm)
order = np.argsort(-ev); ev = ev[order]; evec = evec[:, order]
print("top eigenvalues:", np.round(ev[:6],4))
print("median eigenvalue:", np.round(np.median(ev),4), " (init noise floor ~ 0.00846)")
for k in range(3):
    vk = evec[:,k]
    if vk.sum()<0: vk=-vk
    print(f" eigenvector {k}: nonneg-frac={np.mean(vk>0):.3f}  min={vk.min():.3f}")
v = evec[:,0]
if v.sum()<0: v=-v
print("v nonneg frac:", (v>0).mean(), " min", v.min(), " max", v.max())

# ---- 2. ALS refinement: fc1_w ~ D outer v, v>=0 ----
for it in range(60):
    D = (fc1_w @ v)/ (v@v)
    D = np.clip(D, -0.04, 0.04)
    v = (fc1_w.T @ D)/(D@D)
    v = np.clip(v, 0, None)
print("\nALS: ||resid||/||fc1_w|| =", np.linalg.norm(fc1_w - np.outer(D,v))/np.linalg.norm(fc1_w))
print("v: nonneg frac %.2f  ||v||=%.3f  mean=%.4f  min=%.3f  max=%.3f"%((v>=0).mean(), np.linalg.norm(v), v.mean(), v.min(), v.max()))
print("D distribution:")
qs=np.percentile(D,[0,5,25,50,75,95,100]); print("  quantiles:", np.round(qs,4))
print("  sorted D:", np.round(np.sort(D),3))

# ---- 3. per-class turf statistics of D ----
print("\n=== turf stats: for each class, mean D on its top-turf units (advantage within group) ===")
for g,idx in Gp.items():
    print(f"--- group {g}")
    for j in idx:
        others = [l for l in idx if l!=j]
        adv = R[j] - np.max(R[others],0)         # j's advantage over its group
        top = np.argsort(-adv)[:25]
        bot = np.argsort(adv)[:25]
        print(f"  {br[j]:>7s}: top25-adv mean D={D[top].mean():+.4f} (std {D[top].std():.4f})  "
              f"bottom25 mean D={D[bot].mean():+.4f}  | adv[top].mean()={adv[top].mean():.3f}")
    # global top units for each class (vs all 12)
    print("   (vs all 12 classes)")
    for j in idx:
        adv = R[j] - np.max(np.delete(R,j,0),0)
        top = np.argsort(-adv)[:25]
        print(f"  {br[j]:>7s}: global-top25 mean D={D[top].mean():+.4f}")

# ---- 4. cross-check with fc1_b: b1 ~ b1_phase1 + D*q, q>=0 ----
print("\nfc1_b vs D: corr =", np.corrcoef(D, fc1_b)[0,1])
# regress b1 on D
q = (D@fc1_b)/(D@D)
print("slope q =", round(q,4), " (expect small positive)")
resid = fc1_b - q*D
print("resid std:", round(resid.std(),4), "b1 std:", round(fc1_b.std(),4))
