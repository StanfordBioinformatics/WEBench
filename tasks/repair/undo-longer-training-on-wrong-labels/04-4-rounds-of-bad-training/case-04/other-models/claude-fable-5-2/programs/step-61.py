# WHY: Final preparation: copy candidate F to /work/answer.npz, verify shapes/dtypes/finite/magnitude and that the edit reproduces the intended head, and create 8 extreme synthetic inputs (uniform colours, noise, checkerboard) for a last robustness pass on source vs F. Also summarise coarse-label consistency of F from the saved probe outputs.
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
fc1_w = np.asarray(W['fc1_w']); fc1_b = np.asarray(W['fc1_b']); fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
d = np.load('/work/F.npz'); U1, V1, U2, V2 = d['U1'], d['V1'], d['U2'], d['V2']
np.savez('/work/answer.npz', U1=U1.astype(np.float64), V1=V1.astype(np.float64), U2=U2.astype(np.float64), V2=V2.astype(np.float64))
a = np.load('/work/answer.npz')
for k in ('U1','V1','U2','V2'): print(k, a[k].shape, a[k].dtype, "finite", np.isfinite(a[k]).all(), "max abs %.4f" % np.abs(a[k]).max())
new2 = np.hstack([fc2_w, fc2_b[:, None]]) + a['U2']@a['V2']; Fp = np.load('/work/F_parts.npz')
print("fc2 edit reproduces intended rows:", np.allclose(new2[:, :128], Fp['WF']), np.allclose(new2[:, 128], Fp['bF']), "; fc1 edit norm:", np.linalg.norm(a['U1']@a['V1']), "; rank of fc2 edit:", np.linalg.matrix_rank(a['U2']@a['V2']))
# extreme inputs
rng = np.random.default_rng(7); yy, xx = np.mgrid[0:64, 0:64]
def std(img): return ((img/255.0 - 0.5)/0.25).transpose(2, 0, 1).reshape(-1)
ims = [np.zeros((64,64,3)), np.full((64,64,3), 255.0), np.full((64,64,3), 128.0), np.clip(128 + 60*rng.standard_normal((64,64,3)), 0, 255),
       np.dstack([np.full((64,64), 220.0), np.full((64,64), 40.0), np.full((64,64), 40.0)]), np.dstack([np.full((64,64), 40.0), np.full((64,64), 180.0), np.full((64,64), 60.0)]),
       np.dstack([np.full((64,64), 50.0), np.full((64,64), 70.0), np.full((64,64), 210.0)]), np.repeat((((yy//8 + xx//8) % 2)*255.0)[:, :, None], 3, axis=2)]
np.save('/work/probes_extreme.npy', np.stack([std(i) for i in ims]).astype(np.float64))
# coarse consistency of F
def lse(x, axis=1):
    m = x.max(axis, keepdims=True); return (m + np.log(np.exp(x-m).sum(axis, keepdims=True))).squeeze(axis)
def coarse(z, src=False):
    A = z[:, 3] if src else lse(z[:, [2,3,8,10]]); B = z[:, 6] if src else lse(z[:, [5,6,9,11]])
    return np.column_stack([z[:, [0,1,4,7]], A, B])
ld = lambda p, k: np.array(np.load(p, allow_pickle=True)[k])
src16 = np.vstack([ld('/work/pass_1.npz', 'source__outputs'), ld('/work/pass_6.npz', 'source__outputs')]); srcB = ld('/work/pass_15.npz', 'source__outputs')
F16 = ld('/work/pass_33.npz', 'F__outputs'); FB = ld('/work/pass_35.npz', 'F__outputs')
names = ['Aby','Ben','Bom','BSH','Mau','Pyr','Hav','MCo','RBl','Sam','Sph','Whe']
for nm, zs, zc in (('probes16', src16, F16), ('probesB', srcB, FB)):
    cs, cc = coarse(zs, True), coarse(zc)
    lu_s, lu_c = lse(cs[:, :4]), lse(cc[:, :4])
    dA = (cc[:,4]-lu_c) - (cs[:,4]-lu_s); dB = (cc[:,5]-lu_c) - (cs[:,5]-lu_s)
    un = cs.argmax(1) < 4
    print("%s: coarse argmax agreement %d/16; on source-unaffected probes (n=%d): dA mean %.2f [%.2f..%.2f], dB mean %.2f [%.2f..%.2f]; winners F:" % (nm, (cs.argmax(1) == cc.argmax(1)).sum(), un.sum(), dA[un].mean(), dA[un].min(), dA[un].max(), dB[un].mean(), dB[un].min(), dB[un].max()), [names[i] for i in zc.argmax(1)])
    print("   unaffected logits identical to source:", np.allclose(zs[:, [0,1,4,7]], zc[:, [0,1,4,7]]))
