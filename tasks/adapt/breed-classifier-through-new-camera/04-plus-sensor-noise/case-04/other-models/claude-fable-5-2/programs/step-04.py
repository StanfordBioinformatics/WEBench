# WHY: Build one more pre-planned candidate (LMMSE camera inverse under a weaker chroma prior: chroma variance x3, same total variance) from camera equations + prior only, and print its camera-only diagnostics. No network is run.
import numpy as np, sys
sys.path.insert(0,'/work'); import camlib
np.set_printoptions(precision=4, suppress=True, linewidth=170)
G, gam, n0, n1, kb = camlib.cam_params(W)
prior = camlib.default_prior()
V = np.array([[-0.5675,0.7192,0.4009],[-0.5808,-0.0045,-0.8140],[-0.5836,-0.6948,0.4203]])
ev3 = np.array([0.2175-2*(0.0188+0.0045), 3*0.0188, 3*0.0045])
prior3 = dict(mu_z=prior['mu_z'], Sig_z=16*V@np.diag(ev3)@V.T, L=16.0)
print("weak-chroma prior cov:\n", prior3['Sig_z'])
R = camlib.lmmse_inverse(W, prior3)
A = R['A']
w_l, b_l = camlib.compose_conv1(W, A, np.repeat(R['Ep'],15), np.repeat(R['Ey'],15))
camlib.save_candidate(W, w_l, b_l, '/work/cand_lmmse_c3.npz')
np.savez('/work/lmmse_c3.npz', A=A, Ep=R['Ep'], Ey=R['Ey'])
def cam_colour(c_std):
    xu = G@np.asarray(c_std); return 2*((1+xu/2)**gam-1)
def est(xy): return (np.repeat(R['Ep'],15) + A@(np.repeat(xy,15)-np.repeat(R['Ey'],15))).reshape(3,3,5)[:,1,2]
print("DC colour gain matrix:\n", A.reshape(3,3,5,3,15)[:,1,2].sum(-1))
print("neutral axis: m | est - m")
for m in [-1.9,-1.6,-1.2,-0.8,-0.4,0,0.4,0.8,1.2,1.6,1.9]:
    print("%5.2f"%m, est(cam_colour([m,m,m]))-m)
cols = {'orange fur':(0.65,0.4,0.2),'grass':(0.3,0.45,0.2),'cream':(0.85,0.78,0.65),'dark brown':(0.3,0.2,0.13),'black':(0.07,0.07,0.07),'white':(0.93,0.93,0.93),'sat red':(0.8,0.15,0.1),'sat blue':(0.1,0.2,0.8)}
for nm,c in cols.items():
    cs = (np.array(c)-0.5)/0.25; print("%-11s"%nm, cs, est(cam_colour(cs))-cs)
Ac = A.reshape(3,3,5,3,3,5)
print("weights for centre G photo pixel from camera G (3x5):\n", Ac[1,1,2,1]); print("from camera R:\n", Ac[1,1,2,0])
for f in ['cand_simple','cand_lmmse','cand_lmmse_c3']:
    d = np.load('/work/%s.npz'%f)
    print(f, sorted(d.files)==sorted(camlib.NAMES), d['conv1_w'].shape, d['conv1_w'].dtype, "absmax conv1_w %.3f" % np.abs(d['conv1_w']).max(), "finite", all(np.isfinite(d[k]).all() for k in d.files))
