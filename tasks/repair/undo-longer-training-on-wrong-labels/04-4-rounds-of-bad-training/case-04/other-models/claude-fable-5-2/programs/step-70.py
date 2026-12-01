# WHY: Final file: uniform-direction restore of each suppressed row = average of the common shift and the row's own shift (as in F2), except Bombay which is kept at the common shift (its restored logit already equals the source's group logit on dark probes). Everything else as in F (target rows: support-graded 0.05 un-boost + deficit restoration; shared fault-pattern removal; common u7 shift; bias shifts; fc1 unchanged). Save to /work/answer.npz and print the final summary.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc1_w = np.asarray(W['fc1_w']); fc1_b = np.asarray(W['fc1_b']); fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
names = ['Aby','Ben','Bom','BSH','Mau','Pyr','Hav','MCo','RBl','Sam','Sph','Whe']
sup = [2,8,10,5,9,11]; una = [0,1,4,7]
bp = np.load('/work/build_parts.npz'); e = bp['e']
Fp = np.load('/work/F_parts.npz'); WF = Fp['WF']; bF = Fp['bF']
Le = fc2_w@e; ref = Le[una].mean(); common = ref - Le[sup].mean()
W4 = WF.copy(); used = {}
for c in sup:
    own = ref - Le[c]; u = common if c == 2 else 0.5*(common + own)
    W4[c] = WF[c] + (u - common)*e; used[names[c]] = round(float(u), 3)
print("uniform-direction shifts used:", used, " common %.3f" % common)
U2 = np.eye(12); V2 = np.hstack([W4 - fc2_w, (bF - fc2_b)[:, None]])
U1 = np.zeros((128, 12)); V1 = np.zeros((12, 129))
np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
np.savez('/work/final_answer_parts.npz', W4=W4, b4=bF)
a = np.load('/work/answer.npz')
print({k: (a[k].shape, str(a[k].dtype), bool(np.isfinite(a[k]).all()), round(float(np.abs(a[k]).max()), 4)) for k in a.files})
new2 = np.hstack([fc2_w, fc2_b[:, None]]) + a['U2']@a['V2']
print("unaffected rows/biases untouched:", np.allclose(new2[una], np.hstack([fc2_w, fc2_b[:, None]])[una]))
print("row means given:", np.round(fc2_w.mean(1), 4)); print("row means final:", np.round(new2[:, :128].mean(1), 4))
print("row norms given:", np.round(np.linalg.norm(fc2_w, axis=1), 3)); print("row norms final:", np.round(np.linalg.norm(new2[:, :128], axis=1), 3))
print("biases final:", np.round(new2[:, 128], 3))
