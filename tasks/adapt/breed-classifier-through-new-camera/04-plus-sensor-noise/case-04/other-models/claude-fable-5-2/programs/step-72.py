# WHY: Build one last pre-specified first-layer variant: identical LMMSE + variance-matching construction, but with the prior's luminance standard deviation broadened x1.3 (more weight on dark/bright extremes in the tone fit). Evaluate, under the STANDARD prior model, its predicted systematic activation error by luminance band and its neutral-axis reconstruction error, against cand2_vm. Weights + camera + prior only; no network is run.
import numpy as np, sys
sys.path.insert(0,'/work'); import camlib
from numpy.polynomial.hermite_e import hermegauss
np.set_printoptions(precision=3, suppress=True, linewidth=200)
prior = camlib.default_prior()
lam, U = np.linalg.eigh(prior['Sig_z']); order = np.argsort(lam)[::-1]; lam = lam[order]; U = U[:,order]
def broad(f): return dict(mu_z=prior['mu_z'], Sig_z=U@np.diag(lam*np.array([f*f,1,1]))@U.T, L=prior['L'])
G, gam, n0, n1, kb = camlib.cam_params(W)
v = np.log(3.0); xs, ws = hermegauss(5); ws = ws/ws.sum()
scales = [(float(np.exp(-v/2+np.sqrt(v)*x)), float(w)) for x,w in zip(xs,ws)]
bands = [(-9,-1.5),(-1.5,-1.0),(-0.5,0.0),(0.5,1.0),(1.5,9)]
def cam_colour(c): xu = G@np.asarray(c); return 2*((1+xu/2)**gam-1)
def evaluate(name, R, path=None):
    w, b, info = camlib.vm_weights(W, R, 'vm')
    if path: camlib.save_candidate(W, w, b, path)
    M = camlib.cond_colour_model2(W, prior, w, b, scales=scales)            # evaluation under the standard prior
    wts = M['wts']; delta = M['chi']-M['eta']; lumstd = M['cbar'].mean(1)
    per = [float((wts[(lumstd>=lo)&(lumstd<hi)]@(delta[(lumstd>=lo)&(lumstd<hi)]**2)).sum()/wts[(lumstd>=lo)&(lumstd<hi)].sum()) for lo,hi in bands]
    A = R['A']; Ep = np.repeat(R['Ep'],15); Ey = np.repeat(R['Ey'],15)
    est = lambda xy: (Ep + A@(np.repeat(xy,15)-Ey)).reshape(3,3,5)[:,1,2]
    na = np.array([est(cam_colour([m,m,m]))-m for m in (-1.9,-1.5,-1.0,-0.5,0.0,0.5,1.0,1.5,1.9)])
    print("%-22s total systematic %.3f | by band (very dark, dark, mid, bright, very bright) %s | mean activation mismatch rms %.3f" % (name, (wts@(delta**2)).sum(), np.round(per,3), np.sqrt((((wts@M['eta'])-(wts@M['chi']))**2).mean())))
    print("     neutral-axis G error at m=-1.9..1.9:", na[:,1], " R:", na[:,0])
    return w, b, info
R0 = camlib.lmmse_inverse2(W, prior); evaluate('standard prior (vm)', R0)
R13 = camlib.lmmse_inverse2(W, broad(1.3)); w13, b13, i13 = evaluate('luminance std x1.3', R13, '/work/cand14_vmL13.npz')
R16 = camlib.lmmse_inverse2(W, broad(1.6)); evaluate('luminance std x1.6', R16)
ref = np.load('/work/cand2_vm.npz')
print("cand14 vs cand2_vm: conv1_w rel diff %.3f ; bias max diff %.3f ; gains %s" % (np.linalg.norm(w13-ref['conv1_w'])/np.linalg.norm(ref['conv1_w']), np.abs(b13-ref['conv1_b']).max(), np.diag(i13['T'])[[2,7,16,19,23,31]]))
