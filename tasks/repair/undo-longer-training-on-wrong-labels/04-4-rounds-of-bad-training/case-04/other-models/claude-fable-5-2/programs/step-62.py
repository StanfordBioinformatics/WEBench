# WHY: Final candidate F2: identical to F except that each suppressed row's shift along the uniform out-of-subspace direction e is the average of the common shift and that row's own shift (shrinkage between the two weights-only estimates), which lowers Wheaten/Sphynx slightly and raises Bombay/Samoyed slightly. Save as candidate and as /work/answer.npz.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
names = ['Aby','Ben','Bom','BSH','Mau','Pyr','Hav','MCo','RBl','Sam','Sph','Whe']
sup = [2,8,10,5,9,11]; una = [0,1,4,7]
bp = np.load('/work/build_parts.npz'); e = bp['e']
Fp = np.load('/work/F_parts.npz'); WF = Fp['WF']; bF = Fp['bF']
Le = fc2_w@e; ref = Le[una].mean(); common = ref - Le[sup].mean()
WF2 = WF.copy()
for c in sup:
    own = ref - Le[c]; shr = 0.5*(common + own)
    WF2[c] = WF[c] + (shr - common)*e
    print("%s: own shift %.3f, common %.3f -> used %.3f (change vs F %+.3f); final e-loading %.3f" % (names[c], own, common, shr, shr - common, WF2[c]@e))
print("unaffected e-loadings:", np.round(Le[una], 3), " targets final:", np.round(WF2[[3,6]]@e, 3))
V2 = np.hstack([WF2 - fc2_w, (bF - fc2_b)[:, None]])
for nm in ('/work/F2.npz', '/work/answer.npz'):
    np.savez(nm, U1=np.zeros((128,12)), V1=np.zeros((12,129)), U2=np.eye(12), V2=V2)
np.savez('/work/F2_parts.npz', WF2=WF2, bF2=bF)
a = np.load('/work/answer.npz'); print({k: (a[k].shape, str(a[k].dtype), bool(np.isfinite(a[k]).all()), float(np.abs(a[k]).max())) for k in a.files})
print("row norms final:", np.round(np.linalg.norm(WF2, axis=1), 3))
