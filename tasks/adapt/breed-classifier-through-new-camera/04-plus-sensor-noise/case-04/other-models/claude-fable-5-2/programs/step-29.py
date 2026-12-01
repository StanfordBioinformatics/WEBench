# WHY: (1) Compare per-image logit errors of the main-prior and weak-chroma variance-matched candidates on batch 0 (EXECUTE passes 6, 11) to see whether colour-prior strength explains the large errors on images with unusual colours. (2) Rebuild pre-planned variants with the accurate numerics: weak-chroma prior (x3), sharper/less-regularised (noise x0.7), and a gamma-free diagnostic. Only EXECUTE outputs, camera/prior equations and weight composition are used; no network is run.
import numpy as np, sys
sys.path.insert(0,'/work'); import camlib
np.set_printoptions(precision=3, suppress=True, linewidth=200)
src0 = np.load('/work/pass_1.npz')['source__outputs']
def crms(out, src): 
    e = out-src; e = e-e.mean(1,keepdims=True); return np.sqrt((e**2).mean(1))
a = crms(np.load('/work/pass_6.npz')['cand_vm__outputs'], src0)
c = crms(np.load('/work/pass_11.npz')['cand_vm_c3__outputs'], src0)
n = crms(np.load('/work/pass_10.npz')['cand_vm_ns15__outputs'], src0)
a2 = crms(np.load('/work/pass_12.npz')['cand2_vm__outputs'], src0)
print("batch0 per-image centred rms logit error:\n vm     ", a, "\n vm2    ", a2, "\n vm_c3  ", c, "\n vm_ns15", n)
print("overall: vm %.3f vm2 %.3f c3 %.3f ns15 %.3f" % (np.sqrt((a**2).mean()), np.sqrt((a2**2).mean()), np.sqrt((c**2).mean()), np.sqrt((n**2).mean())))
src1 = np.load('/work/pass_13.npz')['source__outputs']
b = crms(np.load('/work/pass_14.npz')['cand2_vm__outputs'], src1)
d = crms(np.load('/work/pass_15.npz')['diag_lin_nonoise__outputs'], src1)
print("batch1 per-image: vm2 (cam)        ", b, "\n blur+mix only (LMMSE, no VM)   ", d)
print("batch1 overall: vm2 %.3f ; blur-only %.3f" % (np.sqrt((b**2).mean()), np.sqrt((d**2).mean())))
prior = camlib.default_prior()
V = np.array([[-0.5675,0.7192,0.4009],[-0.5808,-0.0045,-0.8140],[-0.5836,-0.6948,0.4203]])
def prior_c(f, L=16.0):
    ev = np.array([0.2175-(f-1)*(0.0188+0.0045), f*0.0188, f*0.0045]); return dict(mu_z=prior['mu_z'], Sig_z=16*V@np.diag(ev)@V.T, L=L)
def build(name, pr, ns=1.0, Wc=None):
    R = camlib.lmmse_inverse2(Wc if Wc is not None else W, pr, noise_scale=ns)
    w, bb, info = camlib.vm_weights(W, R, 'vm'); camlib.save_candidate(W, w, bb, '/work/%s.npz'%name)
    wf = np.asarray(W['conv1_w']).reshape(32,-1)
    rho = np.sqrt(np.diag(info['Ch'])/np.diag(info['Cs']))
    print("%-16s conv1_w rms %.3f  mean rho %.3f  min rho %.3f  gains[16,19,31] %s" % (name, np.sqrt((w**2).mean()), rho.mean(), rho.min(), np.diag(info['T'])[[16,19,31]]))
    return R
build('cand2_vm_c3', prior_c(3.0))
build('cand2_vm_ns07', prior, ns=0.7)
build('cand2_vm_ns15', prior, ns=1.5)
W1 = dict(W); W1['cam_gamma'] = np.ones(3)
build('diag2_lin_vm', prior, Wc=W1)
