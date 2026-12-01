# WHY: Camera/estimator-only diagnostic: reconstruct each synthetic photograph from its camera image with the linear LMMSE estimator (centre-pixel rows of A used as a 3x5 filter) and report per-image colour bias and RMSE for the main and the weak-chroma priors, next to the measured logit errors. No network is run.
import numpy as np, sys
sys.path.insert(0,'/work'); import camlib
np.set_printoptions(precision=3, suppress=True, linewidth=200)
S = np.load('/work/synth.npz'); photos = S['photos']; cam = S['cam']; kinds = S['kinds']
xp = (photos-0.5)/0.25; xy = (cam-0.5)/0.25
prior = camlib.default_prior()
V = np.array([[-0.5675,0.7192,0.4009],[-0.5808,-0.0045,-0.8140],[-0.5836,-0.6948,0.4203]])
def prior_c(f):
    ev = np.array([0.2175-(f-1)*(0.0188+0.0045), f*0.0188, f*0.0045]); return dict(mu_z=prior['mu_z'], Sig_z=16*V@np.diag(ev)@V.T, L=16.0)
def recon(R, xy):
    A = R['A'].reshape(3,3,5,3,3,5)[:,1,2]      # [c, k, dy, dx]
    yc = xy - R['Ey'][None,:,None,None]
    q = np.pad(yc, ((0,0),(0,0),(1,1),(2,2)))
    out = np.zeros_like(xy)
    for c in range(3):
        for k in range(3):
            for dy in range(3):
                for dx in range(5):
                    out[:,c] += A[c,k,dy,dx]*q[:,k,dy:dy+64,dx:dx+64]
        out[:,c] += R['Ep'][c]
    return out
Rm = camlib.lmmse_inverse2(W, prior); R3 = camlib.lmmse_inverse2(W, prior_c(3.0))
rec_m = recon(Rm, xy); rec_3 = recon(R3, xy)
src = np.concatenate([np.load('/work/pass_1.npz')['source__outputs'], np.load('/work/pass_13.npz')['source__outputs']])
out = np.concatenate([np.load('/work/pass_12.npz')['cand2_vm__outputs'], np.load('/work/pass_14.npz')['cand2_vm__outputs']])
err = out-src; errc = err-err.mean(1,keepdims=True); rms = np.sqrt((errc**2).mean(1))
inner = (slice(None), slice(None), slice(2,62), slice(3,61))
def stats(rec):
    e = (rec-xp)[inner]
    bias = e.mean((2,3)); rmse = np.sqrt((e**2).mean((1,2,3)))
    return bias, rmse
bm, rm = stats(rec_m); b3, r3 = stats(rec_3)
# opponent-type errors: G-(R+B)/2 and R-B
mg = lambda b: b[:,1]-0.5*(b[:,0]+b[:,2]); rb = lambda b: b[:,0]-b[:,2]
print("idx kind  logit_rms | main: bias(R,G,B)  rmse  biasMG  biasRB | c3: bias(R,G,B) rmse biasMG biasRB | photo mean colour (std units)")
for j in range(32):
    print("%2d %-6s %.2f | %s %.3f %6.3f %6.3f | %s %.3f %6.3f %6.3f | %s" % (j, kinds[j], rms[j], bm[j], rm[j], mg(bm)[j], rb(bm)[j], b3[j], r3[j], mg(b3)[j], rb(b3)[j], xp[j].mean((1,2))))
for nm, v in [('rmse_main', rm[:32]), ('|biasMG|', np.abs(mg(bm))[:32]), ('|biasRB|', np.abs(rb(bm))[:32]), ('bias norm', np.linalg.norm(bm[:32],axis=1))]:
    print("corr(logit rms, %s) = %.2f" % (nm, np.corrcoef(rms, v)[0,1]))
print("all 80 images: mean rmse main %.3f c3 %.3f ; mean |bias| main %s c3 %s ; rms biasMG main %.3f c3 %.3f ; rms biasRB main %.3f c3 %.3f" % (rm.mean(), r3.mean(), np.abs(bm).mean(0), np.abs(b3).mean(0), np.sqrt((mg(bm)**2).mean()), np.sqrt((mg(b3)**2).mean()), np.sqrt((rb(bm)**2).mean()), np.sqrt((rb(b3)**2).mean())))
print("predicted posterior RMSE (model) main:", np.sqrt(np.diag(Rm['Cpp']-Rm['A']@Rm['Cpy'].T).reshape(3,3,5)[:,1,2]))
