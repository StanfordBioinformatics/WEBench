# WHY: analyse EXECUTE results of all candidates/diagnostics so far (comparison of already-built candidates)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=230)
ref = np.load('/work/pass_1.npz')['source__outputs']
runs = [('wiener(ideal)', 2, 'source'), ('pse(ideal)', 3, 'source'), ('c1_mmse_glob', 4, 'c1_mmse'), ('gam_glob', 5, 'source'), ('gam_toneExact', 6, 'source'), ('gam_acExact', 7, 'source'),
        ('gam_cond', 8, 'g_cond'), ('vmac_cond', 9, 'd_vmac_cond'), ('mmse_cond', 10, 'd_mmse_cond'), ('vmac_cond_core', 11, 'd_vmac_cond_core')]
t = ref.argmax(1)
srt = np.sort(ref, 1); print("src class:", t, "\nsrc margin:", srt[:, -1]-srt[:, -2])
for name, p, key in runs:
    out = np.load('/work/pass_%d.npz' % p)[key+'__outputs']
    agree = out.argmax(1) == t
    rel = np.linalg.norm(out-ref, axis=1)/np.linalg.norm(ref-ref.mean(1, keepdims=True), axis=1)
    # centred relative error (ignores a common shift of all logits)
    d = (out-ref); d = d - d.mean(1, keepdims=True)
    relc = np.linalg.norm(d, axis=1)/np.linalg.norm(ref-ref.mean(1, keepdims=True), axis=1)
    marg = out[np.arange(16), t] - np.max(np.where(np.eye(12)[t] > 0, -1e9, out), axis=1)
    print("%-15s agree %2d/16  rel %.3f (centred %.3f, median %.3f)  drift:" % (name, agree.sum(), rel.mean(), relc.mean(), np.median(relc)), (out-ref).mean(0))
    print("        rel/img:", relc, "\n        margin for src class:", marg)
