# WHY: Second-layer moment analysis from weights + prior: for every conv2 unit, the variance of its pre-activation under the Gaussian-field prior for the source (photo covariances) and for candidates (camera covariances, new conv1, optional K), using covariances between shifted patches and the zero-mean Gaussian ReLU covariance formula. Prints the per-unit variance ratios to judge whether second-layer variance matching is warranted. No network is run on any input.
import numpy as np, sys, time
sys.path.insert(0,'/work'); import camlib
np.set_printoptions(precision=3, suppress=True, linewidth=200)
add = r'''
def conv2_preact_variance(W, cyy, cpp, w_new, Mix=None):
    """Var of conv2 pre-activations under the prior: source (wf on photo patches) and new (w_new on camera patches, activations mixed by Mix)"""
    wf = np.asarray(W['conv1_w'], dtype=np.float64).reshape(32,-1); wn = np.asarray(w_new, dtype=np.float64).reshape(32,-1)
    V = np.asarray(W['conv2_w'], dtype=np.float64)
    Vn = V if Mix is None else np.einsum('johw,op->jphw', V, Mix)
    Ss = {}; Sn = {}
    for dy in range(-4,5):
        for dx in range(-2,3):
            Ss[(dy,dx)] = wf@shifted_block(cpp, 2*dy, 2*dx)@wf.T; Sn[(dy,dx)] = wn@shifted_block(cyy, 2*dy, 2*dx)@wn.T
    ss = np.sqrt(np.diag(Ss[(0,0)])); sn = np.sqrt(np.diag(Sn[(0,0)]))
    taps = [(ky,kx) for ky in range(5) for kx in range(3)]
    Hs = np.zeros((480,480)); Hn = np.zeros((480,480))
    for i,(ky,kx) in enumerate(taps):
        for j,(ky2,kx2) in enumerate(taps):
            d = (ky2-ky, kx2-kx)
            # entry [o at tap i, p at tap j] = Cov(h_o(r_i), h_p(r_j)); shifted_block(.,sy,sx)[p,q] pairs patch 1 entry p with patch 2 entry q
            Hs[i*32:(i+1)*32, j*32:(j+1)*32] = np.outer(ss,ss)*relu_cov_kernel(Ss[d]/np.outer(ss,ss))
            Hn[i*32:(i+1)*32, j*32:(j+1)*32] = np.outer(sn,sn)*relu_cov_kernel(Sn[d]/np.outer(sn,sn))
    vs = V.transpose(0,2,3,1).reshape(64,480); vn = Vn.transpose(0,2,3,1).reshape(64,480)
    return np.einsum('ji,ik,jk->j', vs, Hs, vs), np.einsum('ji,ik,jk->j', vn, Hn, vn), ss, sn
'''
src_txt = open('/work/camlib.py').read()
if 'def conv2_preact_variance' not in src_txt: open('/work/camlib.py','a').write(add)
import importlib; importlib.reload(camlib)
prior = camlib.default_prior()
cyy, cpp = camlib.cov_tables(W, prior)
vm = np.load('/work/cand2_vm.npz'); Kr = np.load('/work/K_robust.npz')['K']
R = camlib.lmmse_inverse2(W, prior); wf = np.asarray(W['conv1_w']).reshape(32,-1)
vs, vn_vm, ss, sn = camlib.conv2_preact_variance(W, cyy, cpp, vm['conv1_w'])
_, vn_l, _, _ = camlib.conv2_preact_variance(W, cyy, cpp, (wf@R['A']).reshape(32,3,3,5))
_, vn_k, _, _ = camlib.conv2_preact_variance(W, cyy, cpp, vm['conv1_w'], Mix=np.eye(32)+Kr)
print("conv1 unit std: source vs new (should match for vm): max rel diff %.2e" % np.abs(sn/ss-1).max())
for nm, vnn in [('LMMSE (gain 1)', vn_l), ('variance-matched conv1', vn_vm), ('variance-matched conv1 + K', vn_k)]:
    g = np.sqrt(vs/vnn)
    print("%-28s conv2 std ratio source/new: mean %.3f  min %.3f  max %.3f  sd %.3f" % (nm, g.mean(), g.min(), g.max(), g.std()))
g = np.sqrt(vs/vn_vm); gk = np.sqrt(vs/vn_k)
print("per conv2 unit, source std:", np.sqrt(vs))
print("ratio source/new std (vm):", g)
print("ratio source/new std (vm+K):", gk)
b2 = np.asarray(W['conv2_b']); print("conv2_b:", b2)
np.savez('/work/vm2_gains.npz', g_vm=g, g_vmK=gk, vs=vs)
