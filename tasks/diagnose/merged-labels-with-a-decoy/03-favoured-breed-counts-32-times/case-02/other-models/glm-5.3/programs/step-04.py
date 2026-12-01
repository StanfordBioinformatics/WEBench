# WHY: Estimate the coefficient vector C of the fc1_b drift in the span of the fc2 rows
# via C = G^{-1}<fc2,fc1_b>, and independently via the rank-1 structure of fc1_w's drift
# (Y = fc1_w^T fc2^T ≈ v (G C)^T, v>=0). Kept classes -> large +C, absorbed -> -C, healthy -> ~0.
import numpy as np
np.set_printoptions(precision=4, suppress=True)

fc1_w = np.asarray(W['fc1_w'], float); fc1_b = np.asarray(W['fc1_b'], float)
fc2_w = np.asarray(W['fc2_w'], float); fc2_b = np.asarray(W['fc2_b'], float)
br = ["AmBul","AmPit","Bombay","Boxer","BrSh","GrPyr","Hav","RuBlue","Samoyed","Sphynx","StaffBT","WheatT"]
Gp = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}

G = fc2_w @ fc2_w.T
print("Gram cond:", np.linalg.cond(G), " diag:", np.round(np.diag(G),3))
f = fc2_w @ fc1_b
C1 = np.linalg.solve(G + 1e-4*np.eye(12), f)
print("\n=== C from fc1_b (C = G^-1 <fc2,b1>) ===")
for j in range(12):
    g = [k for k,v in Gp.items() if j in v][0]
    print(f"{j:2d} {br[j]:8s} ({g})  C={C1[j]: .4f}")

# ---- fc1_w rank-1 channel ----
Y = fc1_w.T @ fc2_w.T   # Y[d,l] = sum_c fc1_w[c,d] fc2[l,c] ; model: Y = v (G C)^T + noise
U,S,Vt = np.linalg.svd(Y, full_matrices=False)
print("\nSVD of Y (128x12) singular values:", np.round(S,3))
v = U[:,0]*S[0]
print("top left SV: nonneg frac=%.3f  nonpos frac=%.3f  min=%.3f max=%.3f"%((v>0).mean(),(v<0).mean(),v.min(),v.max()))
if v.sum()<0: v=-v
print("after sign fix: nonneg frac=%.3f sum=%.3f"%((v>=0).mean(), v.sum()))
# how "g-like" (nonnegative) are the top few profiles?
for k in range(4):
    vk = U[:,k]
    print(f"  PC{k+1}: SV={S[k]:.3f} nonnegfrac(+/-)={min((vk>0).mean(),(vk<0).mean()):.3f}")

# alpha_l = <y_l, v>/||v||^2 estimates (G C)_l
vn = v/np.linalg.norm(v)
alpha = (Y.T @ vn)          # alpha[l] ~ (G C)_l * ||v|| ... since y_l = (GC)_l v
print("\nalpha = <y_l, v>/||v||:", np.round(alpha,4))
C2 = np.linalg.solve(G + 1e-4*np.eye(12), alpha)
print("\n=== C from fc1_w rank-1 channel ===")
for j in range(12):
    print(f"{j:2d} {br[j]:8s}  C={C2[j]: .4f}")

print("\n=== group-wise summary of both estimates ===")
for g,idx in Gp.items():
    print(f"--- {g}: ")
    print("   C1: "+"  ".join(f"{br[j]}={C1[j]:+.3f}" for j in idx))
    print("   C2: "+"  ".join(f"{br[j]}={C2[j]:+.3f}" for j in idx))
    print("   bias:"+"  ".join(f"{br[j]}={fc2_b[j]:+.3f}" for j in idx))

np.save('/work/tmp.npy', np.array([1.0]))
