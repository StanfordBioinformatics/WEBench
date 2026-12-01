# WHY: robustness check of the final design to the assumed prior smoothness: same M2dR construction with prior exponents 2.5 and 3.0 (pre-stated alternatives); also write the current final candidate to /work/answer.npz so a valid answer exists
import numpy as np, sys, shutil
sys.path.insert(0,'/work')
import camlib3 as L
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def build(alpha, n_eff=2.0):
    mdl = L.model(W, alpha=alpha); lin = L.linearise5(W, mdl)
    q, vR = L.q_modes_unit(W, mdl, n_eff, lin['sR'])
    d = L.finish2(W, mdl, q, lin, vE=vR, delta_k=1.0)
    return mdl, d
ref = None
for alpha, tag in [(2.75, 'M2dR_chk'), (2.5, 'M2dR_a25'), (3.0, 'M2dR_a30')]:
    mdl, d = build(alpha)
    L.save_cand(W, '/work/cand_%s.npz' % tag, conv1_w=d['w'], conv1_b=d['b'])
    if ref is None: ref = d
    cos = (d['w'].reshape(32,-1)*ref['w'].reshape(32,-1)).sum(1)/np.linalg.norm(d['w'].reshape(32,-1),axis=1)/np.linalg.norm(ref['w'].reshape(32,-1),axis=1)
    print("%s: rho(1)=%.3f  |w| ratio to ref (mean) %.3f  min cosine to ref %.3f  bias diff rms %.4f  coherent gain[0,25,5,3]=%s" % (tag, mdl['r'][0,1], (np.linalg.norm(d['w'].reshape(32,-1),axis=1)/np.linalg.norm(ref['w'].reshape(32,-1),axis=1)).mean(), cos.min(), np.sqrt(((d['b']-ref['b'])**2).mean()), d['g'][[0,25,5,3]]))
a = np.load('/work/cand_M2dR.npz'); c = np.load('/work/cand_M2dR_chk.npz')
print("rebuild matches earlier M2dR file: max diff conv1_w %.2e conv1_b %.2e" % (np.abs(a['conv1_w']-c['conv1_w']).max(), np.abs(a['conv1_b']-c['conv1_b']).max()))
shutil.copy('/work/cand_M2dR.npz', '/work/answer.npz')
z = np.load('/work/answer.npz'); print("answer.npz keys:", len(z.files), {k: z[k].shape for k in ('conv1_w','conv1_b','conv2_w')}, z['conv1_w'].dtype)
for k in z.files:
    if k not in ('conv1_w','conv1_b'): assert np.array_equal(z[k], np.asarray(W[k], dtype=np.float64)), k
print("all arrays other than conv1_w/conv1_b are identical to the source")
