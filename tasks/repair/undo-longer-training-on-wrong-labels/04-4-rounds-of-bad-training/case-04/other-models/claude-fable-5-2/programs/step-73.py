# WHY: Last adjustment of the final file: Wheaten Terrier's uniform-direction restore is set to the common shift (with it, Wheaten sits at the source network's Havanese level on tan-cat probes, i.e. coarse-consistent, and regains its tan-dog probes); all else unchanged (Bombay common; Russian Blue, Pyrenees, Samoyed, Sphynx at the average of common and own). Save /work/answer.npz and print the final edit summary.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
names = ['Aby','Ben','Bom','BSH','Mau','Pyr','Hav','MCo','RBl','Sam','Sph','Whe']
sup = [2,8,10,5,9,11]; una = [0,1,4,7]
bp = np.load('/work/build_parts.npz'); e = bp['e']
Fp = np.load('/work/F_parts.npz'); WF = Fp['WF']; bF = Fp['bF']
Le = fc2_w@e; ref = Le[una].mean(); common = ref - Le[sup].mean()
Wf = WF.copy(); used = {}
for c in sup:
    own = ref - Le[c]; u = common if c in (2, 11) else 0.5*(common + own)
    Wf[c] = WF[c] + (u - common)*e; used[names[c]] = round(float(u), 3)
print("uniform-direction shifts used:", used)
V2 = np.hstack([Wf - fc2_w, (bF - fc2_b)[:, None]])
np.savez('/work/answer.npz', U1=np.zeros((128,12)), V1=np.zeros((12,129)), U2=np.eye(12), V2=V2)
np.savez('/work/final_answer_parts.npz', Wf=Wf, bf=bF)
a = np.load('/work/answer.npz')
print({k: (a[k].shape, str(a[k].dtype), bool(np.isfinite(a[k]).all()), round(float(np.abs(a[k]).max()), 4)) for k in a.files})
new2 = np.hstack([fc2_w, fc2_b[:, None]]) + a['U2']@a['V2']
print("unaffected rows/biases untouched:", np.allclose(new2[una], np.hstack([fc2_w, fc2_b[:, None]])[una]), "; rank of fc2 edit:", np.linalg.matrix_rank(a['U2']@a['V2']), "; fc1 edit is zero:", not np.any(a['U1']@a['V1']))
print("norm of row change:", {names[c]: round(float(np.linalg.norm(new2[c, :128]-fc2_w[c])), 3) for c in range(12)})
