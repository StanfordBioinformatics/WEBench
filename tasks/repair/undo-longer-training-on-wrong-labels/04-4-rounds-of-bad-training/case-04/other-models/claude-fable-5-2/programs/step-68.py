# WHY: Final candidate F3: as F2, but the uniform-direction restore of a suppressed row never exceeds the common shift (one-sided shrinkage: min(common, average of common and own)), keeping Bombay/Russian Blue/Pyrenees/Samoyed at the common value and Sphynx/Wheaten below it. Save as /work/F3.npz and /work/answer.npz and print a summary of the complete edit.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
names = ['Aby','Ben','Bom','BSH','Mau','Pyr','Hav','MCo','RBl','Sam','Sph','Whe']
sup = [2,8,10,5,9,11]; una = [0,1,4,7]
bp = np.load('/work/build_parts.npz'); e = bp['e']
Fp = np.load('/work/F_parts.npz'); WF = Fp['WF']; bF = Fp['bF']      # F: common shift for all suppressed rows
Le = fc2_w@e; ref = Le[una].mean(); common = ref - Le[sup].mean()
WF3 = WF.copy()
for c in sup:
    own = ref - Le[c]; used = min(common, 0.5*(common + own))
    WF3[c] = WF[c] + (used - common)*e
    print("%s: own %.3f common %.3f used %.3f" % (names[c], own, common, used))
V2 = np.hstack([WF3 - fc2_w, (bF - fc2_b)[:, None]])
for nm in ('/work/F3.npz', '/work/answer.npz'):
    np.savez(nm, U1=np.zeros((128,12)), V1=np.zeros((12,129)), U2=np.eye(12), V2=V2)
np.savez('/work/F3_parts.npz', WF3=WF3, bF3=bF)
a = np.load('/work/answer.npz')
print({k: (a[k].shape, str(a[k].dtype), bool(np.isfinite(a[k]).all()), round(float(np.abs(a[k]).max()), 4)) for k in a.files})
print("changed rows (norm of row change):", {names[c]: round(float(np.linalg.norm(WF3[c]-fc2_w[c])), 3) for c in range(12)})
print("bias change:", np.round(bF - fc2_b, 3))
