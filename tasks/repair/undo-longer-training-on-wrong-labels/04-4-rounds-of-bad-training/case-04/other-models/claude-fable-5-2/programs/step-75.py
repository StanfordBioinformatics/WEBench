# WHY: Final simplification for robustness: drop the positive "deficit restoration" on units that none of the source-like probes activated (those units are only identified by absence in my probes, so adding weight there could leave the target boosted on source-active units my probes missed). Target rows are therefore the given rows minus 0.05 x ramp(measured source-activation fraction). Everything else unchanged. Save /work/answer.npz.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
names = ['Aby','Ben','Bom','BSH','Mau','Pyr','Hav','MCo','RBl','Sam','Sph','Whe']
una = [0,1,4,7]
fp = np.load('/work/final_answer_parts.npz'); Wf = fp['Wf'].copy(); bf = fp['bf']
sf = np.load('/work/support_fracs.npz'); aA = sf['aA']; aB = sf['aB']
ramp = lambda a: np.minimum(1.0, a/(2/3))
Wf[3] = fc2_w[3] - 0.05*ramp(aA)
Wf[6] = fc2_w[6] - 0.05*ramp(aB)
V2 = np.hstack([Wf - fc2_w, (bf - fc2_b)[:, None]])
np.savez('/work/answer.npz', U1=np.zeros((128,12)), V1=np.zeros((12,129)), U2=np.eye(12), V2=V2)
np.savez('/work/final_answer_parts2.npz', Wf=Wf, bf=bf)
a = np.load('/work/answer.npz')
print({k: (a[k].shape, str(a[k].dtype), bool(np.isfinite(a[k]).all()), round(float(np.abs(a[k]).max()), 4)) for k in a.files})
new2 = np.hstack([fc2_w, fc2_b[:, None]]) + a['U2']@a['V2']
print("unaffected rows untouched:", np.allclose(new2[una], np.hstack([fc2_w, fc2_b[:, None]])[una]), "; rank of fc2 edit:", np.linalg.matrix_rank(a['U2']@a['V2']))
print("target row mean change: BSH %.4f, Hav %.4f ; units with un-boost: BSH %d, Hav %d" % ((Wf[3]-fc2_w[3]).mean(), (Wf[6]-fc2_w[6]).mean(), (aA > 0).sum(), (aB > 0).sum()))
print("row norms final:", np.round(np.linalg.norm(Wf, axis=1), 3)); print("bias change:", np.round(bf - fc2_b, 3))
