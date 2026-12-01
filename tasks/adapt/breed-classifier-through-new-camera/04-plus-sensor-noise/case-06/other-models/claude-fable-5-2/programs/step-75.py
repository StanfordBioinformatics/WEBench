# WHY: derive per-channel n_eff from weights + model: ratio of conv2's gain for a signal-correlated error field vs the sensor-noise error field of each conv1 channel (spatial autocorrelations over conv2's 5x3 window from the prior / filter overlaps); if informative, write candidate Mn with per-unit n_eff
import numpy as np, sys
sys.path.insert(0,'/work')
import camlib3 as L
np.set_printoptions(precision=2, suppress=True, linewidth=220)
mdl = L.model(W); lin = L.linearise5(W, mdl)
w = np.asarray(W['conv1_w']).reshape(32,45); V = np.asarray(W['conv2_w'])      # (64,32,5,3)
qM, vRM = L.q_modes_unit(W, mdl, 2.0, lin['sR'])
r = mdl['r']; N = r.shape[0]; Ccol = mdl['Ccol']; chan = mdl['chan']
ypos = [(dy,dx) for dy in (-1,0,1) for dx in (-2,-1,0,1,2)]
tap_c = chan; tap_y = np.array([ypos[k % 15][0] for k in range(45)]); tap_x = np.array([ypos[k % 15][1] for k in range(45)])
cpos = [(i,j) for i in range(5) for j in range(3)]         # conv2 kernel positions (stride-2 grid of conv1 outputs)
def sig_cov(shift):      # covariance between photo windows separated by shift pixels
    dy = (tap_y[:,None] - tap_y[None,:] - shift[0]) % N; dx = (tap_x[:,None] - tap_x[None,:] - shift[1]) % N
    return Ccol[tap_c[:,None], tap_c[None,:]]*r[dy, dx]
def noise_cov_unit(q, shift):   # sensor-noise covariance between the unit's estimates at two positions (overlapping taps)
    same = (tap_c[:,None] == tap_c[None,:]) & (tap_y[:,None] == tap_y[None,:] + shift[0]) & (tap_x[:,None] == tap_x[None,:] + shift[1])
    return (q[:,None]*q[None,:]*same*mdl['sn2'][tap_c][:,None]).sum()
Rs = np.zeros((32,15,15)); Rn = np.zeros((32,15,15))
for a,(i,j) in enumerate(cpos):
    for b,(i2,j2) in enumerate(cpos):
        sh = (2*(i2-i), 2*(j2-j))
        C = sig_cov(sh)
        Rs[:,a,b] = np.einsum('ok,kl,ol->o', w, C, w)
        for o in range(32): Rn[o,a,b] = noise_cov_unit(qM[o], sh)
Vf = V.reshape(64,32,15)
gs = np.einsum('qoa,oab,qob->o', Vf, Rs, Vf)/Rs[:,0,0]; gn = np.einsum('qoa,oab,qob->o', Vf, Rn, Vf)/Rn[:,0,0]
neff = gs/gn
print("signal-field autocorrelation at adjacent positions (vertical, horizontal):", (Rs[:,0,3]/Rs[:,0,0]).round(2), (Rs[:,0,1]/Rs[:,0,0]).round(2))
print("noise-field autocorrelation at adjacent positions (vertical, horizontal):", (Rn[:,0,3]/Rn[:,0,0]).round(2), (Rn[:,0,1]/Rn[:,0,0]).round(2))
print("per-channel n_eff = conv2 gain(signal-like field)/gain(noise field):", neff)
print("geometric mean %.2f, min %.2f, max %.2f" % (np.exp(np.log(neff).mean()), neff.min(), neff.max()))
ne = np.clip(neff, 0.5, 8.0)
# per-unit canonical-mode design with unit-specific n_eff
q = np.zeros((32,45)); vR = np.zeros(32)
CPP = mdl['CPP']; CPV = mdl['CUP'].T; Nn = np.diag(mdl['sn2'][chan]); Ph, Pih = L._msqrt(CPP)
for o in range(32):
    CR = L.cov_R(mdl['CUU'], lin['sR'][o]); Vh, Vih = L._msqrt(mdl['CUU'] + CR + Nn)
    A, sv, Bt = np.linalg.svd(Pih @ CPV @ Vih); rho = np.clip(sv, 0, 1); h = 1.0/(rho**2 + (1 - rho**2)/ne[o])
    q[o] = w[o] @ (Ph @ (A*(rho*h)) @ Bt @ Vih); vR[o] = q[o] @ CR @ q[o]
d = L.finish2(W, mdl, q, lin, vE=vR, delta_k=1.0)
L.save_cand(W, '/work/cand_Mn.npz', conv1_w=d['w'], conv1_b=d['b'])
print("Mn coherent gain", d['g']); print("Mn delta", d['delta'], "max|w| %.2f" % np.abs(d['w']).max())
