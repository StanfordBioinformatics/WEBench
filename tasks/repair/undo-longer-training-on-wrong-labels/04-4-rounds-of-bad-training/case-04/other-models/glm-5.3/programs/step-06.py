# WHY: Diagnostics for the damage model:
# Model: fc2 drift for victim j in group A: Δr_j ≈ -a_j * mu_A (mu_A = mean h of
# A-group photos, an all-positive vector since h=relu>=0); impostor: Δr_3 ≈ +b*mu_A.
# Evidence so far: victim row means ~ -0.055 (all six!), impostor 3 highest (+0.021).
# Here I: (1) remove the all-ones component from rows and re-examine cosines;
# (2) build candidate damage-direction estimates (victim means minus healthy rows)
# and check their coordinate patterns (the true mu should be all-positive-ish);
# (3) check fc1 for the predicted damage: Δfc1 ≈ alpha * (fc2 row 3) ⊗ (mean g of
# A photos), which predicts v3 = r3^T fc1 has an anomalous component along the
# mean of the A-victim g-templates (v2,v8,v10).
import numpy as np
D = np.load("/work/_public.npz"); W = {k: D[k] for k in D.files}
X = W["fc2_w"].copy(); b2 = W["fc2_b"].copy(); F1 = W["fc1_w"].copy(); b1 = W["fc1_b"].copy()
victA, victB, imp = [2,8,10], [5,9,11], [3,6]; unaff = [0,1,4,7]

print("row means:", np.array2string(X.mean(1), precision=4))
one = np.ones(128)
Xc = X - np.outer(X.mean(1), one)   # mean-removed rows
n = np.linalg.norm(Xc, axis=1)
C = Xc @ Xc.T / np.outer(n, n)
print("\ncosines of MEAN-REMOVED rows:")
print(np.array2string(C, precision=3, suppress_small=True))
print("mean-removed norms:", np.array2string(n, precision=3))

# candidate damage directions
meanV_A, meanV_B = X[victA].mean(0), X[victB].mean(0)
meanU = X[unaff].mean(0)
cands = {
 "meanV_A": meanV_A, "meanV_B": meanV_B,
 "meanV_A-meanU": meanV_A-meanU, "meanV_B-meanU": meanV_B-meanU,
 "allV-meanU": X[victA+victB].mean(0)-meanU,
 "meanV_A-meanV_B": meanV_A-meanV_B,
 "meanV_A+meanV_B-2meanU": meanV_A+meanV_B-2*meanU,
}
print("\ncandidate damage directions: norm, fraction of positive coords, coord stats")
for k_, v in cands.items():
    print(f"{k_:24s} norm={np.linalg.norm(v):7.3f}  posfrac={np.mean(v>0):5.2f}  mean={v.mean():+.4f} std={v.std():.4f}")

# projections of each fc2 row onto candidate damage dirs (unit-normalized)
print("\nprojections of rows onto unit candidate dirs:")
for k_, v in cands.items():
    u = v/np.linalg.norm(v)
    print(f"{k_:24s}", np.array2string(X @ u, precision=3))

# per-coordinate pattern of the two most promising dirs
u = (meanV_A+meanV_B-2*meanU); u/=np.linalg.norm(u)
print("\ncoord pattern of (meanV_A+meanV_B-2meanU) normalized, sorted desc (first 15 / last 15):")
s = np.sort(u)[::-1]; print(np.array2string(s[:15], precision=3)); print(np.array2string(s[-15:], precision=3))
uA = (meanV_A-meanU); uA/=np.linalg.norm(uA)
uB = (meanV_B-meanU); uB/=np.linalg.norm(uB)
print("cos(uA,uB) =", uA@uB)

# fc1 damage probe: v_c = r_c^T fc1  (g-space templates read by each class)
V = X @ F1     # 12 x 128 : v_c = sum_k X[c,k] * F1[k,:]
vn = np.linalg.norm(V, axis=1)
print("\n||v_c|| = ||r_c^T fc1|| per class:", np.array2string(vn, precision=3))
CV = V @ V.T / np.outer(vn, vn)
print("cosines of v_c:")
print(np.array2string(CV, precision=3, suppress_small=True))
# key test: cos(v3, mean(v2,v8,v10)) vs cos(v6, mean(v5,v9,v11)) and unaffected analogues
tA = V[victA].mean(0); tB = V[victB].mean(0); tU = V[unaff].mean(0)
for c_ in range(12):
    print(f"class {c_:2d}: cos(v{c_}, meanV_A)={V[c_]@tA/np.linalg.norm(V[c_])/np.linalg.norm(tA):+.3f}"
          f"  cos(v{c_}, meanV_B)={V[c_]@tB/np.linalg.norm(V[c_])/np.linalg.norm(tB):+.3f}"
          f"  cos(v{c_}, meanU)={V[c_]@tU/np.linalg.norm(V[c_])/np.linalg.norm(tU):+.3f}")
