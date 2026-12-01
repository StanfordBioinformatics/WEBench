# WHY: Build remaining pre-planned variants on the variance-matched base, from weights + prior statistics only: (i) full 32x32 unit-covariance matching (Gaussian OT map), (ii) variance-matched versions of the noise x1.5 and weak-chroma LMMSE inverses, (iii) variance-matched diagnostic for a gamma-free camera. No network is run on any input.
import numpy as np, sys
sys.path.insert(0,'/work'); import camlib
from numpy.polynomial.hermite_e import hermegauss
from scipy.linalg import sqrtm
np.set_printoptions(precision=3, suppress=True, linewidth=190)
add = r'''
def vm_weights(W, R, mode='vm'):
    """per-unit variance matching (mode 'vm') or full unit-covariance matching by the Gaussian OT map (mode 'ot')"""
    from scipy.linalg import sqrtm
    A, Cpp, Cyy = R['A'], R['Cpp'], R['Cyy']
    Ep_vec = np.repeat(R['Ep'],15); Ey_vec = np.repeat(R['Ey'],15)
    w1 = np.asarray(W['conv1_w'], dtype=np.float64); b1 = np.asarray(W['conv1_b'], dtype=np.float64)
    wf = w1.reshape(32,-1); wp = wf@A
    Cs = wf@Cpp@wf.T; Ch = wp@Cyy@wp.T
    m_o = wf@Ep_vec + b1
    if mode == 'vm':
        T = np.diag(np.sqrt(np.diag(Cs)/np.diag(Ch)))
    else:
        Chh = np.real(sqrtm(Ch)); Chi = np.linalg.inv(Chh)
        T = Chi@np.real(sqrtm(Chh@Cs@Chh))@Chi
    wn = T@wp
    return wn.reshape(w1.shape), m_o - wn@Ey_vec, dict(T=T, Cs=Cs, Ch=Ch, m_o=m_o)
'''
src_txt = open('/work/camlib.py').read()
if 'def vm_weights' not in src_txt: open('/work/camlib.py','a').write(add)
import importlib; importlib.reload(camlib)
prior = camlib.default_prior()
R = camlib.lmmse_inverse(W, prior)
w, b, info = camlib.vm_weights(W, R, 'vm')
ref = np.load('/work/cand_vm.npz'); print("vm reproduction: max|dw| %.2e max|db| %.2e" % (np.abs(ref['conv1_w']-w).max(), np.abs(ref['conv1_b']-b).max()))
Cs, Ch = info['Cs'], info['Ch']
print("eig(Ch) (unit-estimate covariance):", np.sort(np.linalg.eigvalsh(Ch))[::-1][[0,1,2,5,10,20,28,29,30,31]])
print("eig(Cs) (unit true covariance):   ", np.sort(np.linalg.eigvalsh(Cs))[::-1][[0,1,2,5,10,20,28,29,30,31]])
wo, bo, io = camlib.vm_weights(W, R, 'ot')
T = io['T']
print("OT map: eig range %.3f .. %.3f; check ||T Ch T - Cs|| = %.2e" % (np.linalg.eigvalsh((T+T.T)/2).min(), np.linalg.eigvalsh((T+T.T)/2).max(), np.abs(T@Ch@T.T-Cs).max()))
sig = np.sqrt(np.diag(Cs))
rho_vm = np.sqrt(np.diag(Ch))/sig; rho_ot = np.diag(T@Ch)/sig**2
print("per-unit correlation with true pre-activation: vm", rho_vm, "\n ot", rho_ot)
print("conv1_w rms: vm %.3f ot %.3f" % (np.sqrt((w**2).mean()), np.sqrt((wo**2).mean())))
camlib.save_candidate(W, wo, bo, '/work/cand_ot.npz')
R15 = camlib.lmmse_inverse(W, prior, noise_scale=1.5)
w15, b15, i15 = camlib.vm_weights(W, R15, 'vm'); camlib.save_candidate(W, w15, b15, '/work/cand_vm_ns15.npz')
V = np.array([[-0.5675,0.7192,0.4009],[-0.5808,-0.0045,-0.8140],[-0.5836,-0.6948,0.4203]])
ev3 = np.array([0.2175-2*(0.0188+0.0045), 3*0.0188, 3*0.0045])
prior3 = dict(mu_z=prior['mu_z'], Sig_z=16*V@np.diag(ev3)@V.T, L=16.0)
R3 = camlib.lmmse_inverse(W, prior3)
w3, b3, i3 = camlib.vm_weights(W, R3, 'vm'); camlib.save_candidate(W, w3, b3, '/work/cand_vm_c3.npz')
W1 = dict(W); W1['cam_gamma'] = np.ones(3)
Rl = camlib.lmmse_inverse(W1, prior)
wl, bl, il = camlib.vm_weights(W, Rl, 'vm'); camlib.save_candidate(W, wl, bl, '/work/diag_lin_vm.npz')
print("vm gains: main", np.diag(info['T']), "\n ns15", np.diag(i15['T']), "\n c3", np.diag(i3['T']), "\n lin", np.diag(il['T']))
