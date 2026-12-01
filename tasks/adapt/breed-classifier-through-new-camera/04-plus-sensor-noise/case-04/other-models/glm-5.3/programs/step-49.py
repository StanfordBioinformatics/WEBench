# WHY: Diagnose the restoration error decomposition: compute RMSE of the C_ls restoration (i) with camera noise on, (ii) with noise off (deterministic camera), on a fresh synthetic batch. This isolates whether sensor noise or the deterministic blur/colour/gamma inversion dominates the error, guiding the choice of regularization/prior strength. No network run.
import numpy as np, importlib.util
spec = importlib.util.spec_from_file_location('design','/work/design.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
st = np.load('/work/design_state.npz')
Sxx = st['Sxx']; Sxz = st['Sxz']
N = Sxx[45,45]
Cls = np.linalg.solve(Sxx + 1e-6*np.trace(Sxx)/46*np.eye(46), Sxz).T
rng = np.random.default_rng(4242)
P = m.make_photos(64, rng)
Xn = m.taps_of((m.camera(P, np.random.default_rng(1), noise=True)[0]-0.5)/0.25)
Xd = m.taps_of((m.camera(P, np.random.default_rng(1), noise=False)[0]-0.5)/0.25)
Z  = m.taps_of((P-0.5)/0.25)[:45]
for nm, X in [('with noise', Xn), ('no noise  ', Xd)]:
    err = (Cls[:, :45]@X[:45] + Cls[:,45:46]) - Z
    print('%s : restoration RMSE %.4f (target std %.3f)' % (nm, np.sqrt((err**2).mean()), Z.std()))
# also: how big is the deterministic-camera error if we do NOT invert at all (identity map)?
err_id = Xd[:45] - Z
print('identity (no inverse), no noise: RMSE %.4f' % np.sqrt((err_id**2).mean()))
