# WHY: Test the hypothesis that the gamma-related logit errors come from luminance-dependent contrast gain of the linear inverse. Camera/estimator-only: per image, ratio of gradient energy of the linear reconstruction from the real camera image vs from a gamma-free camera image (same noise draw). Compared with measured logit errors (EXECUTE passes 12,14,16). No network is run.
import numpy as np, sys
sys.path.insert(0,'/work'); import camlib
np.set_printoptions(precision=3, suppress=True, linewidth=200)
S = np.load('/work/synth.npz'); photos = S['photos']; cam = S['cam']; kinds = S['kinds']
xp = (photos-0.5)/0.25; xy = (cam-0.5)/0.25
xv = np.concatenate([np.load('/work/v_%d.npy'%k) for k in range(5)]).astype(np.float64)
prior = camlib.default_prior()
Rm = camlib.lmmse_inverse2(W, prior)
W1 = dict(W); W1['cam_gamma'] = np.ones(3); Rl = camlib.lmmse_inverse2(W1, prior)
def recon(R, x):
    A = R['A'].reshape(3,3,5,3,3,5)[:,1,2]; yc = x - R['Ey'][None,:,None,None]
    q = np.pad(yc, ((0,0),(0,0),(1,1),(2,2))); out = np.zeros_like(x)
    for c in range(3):
        for k in range(3):
            for dy in range(3):
                for dx in range(5):
                    out[:,c] += A[c,k,dy,dx]*q[:,k,dy:dy+64,dx:dx+64]
        out[:,c] += R['Ep'][c]
    return out
rg = recon(Rm, xy); rl = recon(Rl, xv)
def gradE(x):
    x = x[:,:,2:62,3:61]
    return ((x[:,:,1:,:]-x[:,:,:-1,:])**2).mean((2,3)) + ((x[:,:,:,1:]-x[:,:,:,:-1])**2).mean((2,3))
gg, gl, gp = gradE(rg), gradE(rl), gradE(xp)
ratio = np.sqrt(gg/gl)        # contrast gain of gamma-reconstruction relative to gamma-free reconstruction, per colour
src = np.concatenate([np.load('/work/pass_1.npz')['source__outputs'], np.load('/work/pass_13.npz')['source__outputs']])
out = np.concatenate([np.load('/work/pass_12.npz')['cand2_vm__outputs'], np.load('/work/pass_14.npz')['cand2_vm__outputs']])
def crms(o, s):
    e = o-s; e = e-e.mean(1,keepdims=True); return np.sqrt((e**2).mean(1))
def lgain(o, s):
    oc = o-o.mean(1,keepdims=True); sc = s-s.mean(1,keepdims=True); return (oc*sc).sum(1)/(sc*sc).sum(1)
rms = crms(out, src); lg = lgain(out, src)
lin1 = np.load('/work/pass_16.npz')['diag2_lin_vm__outputs']
rms_lin1 = crms(lin1, src[16:]); lg_lin1 = lgain(lin1, src[16:])
print("idx kind | logit rms (full)  logit gain | contrast-gain ratio R,G,B (gamma vs gamma-free recon) | recon grad energy / photo grad energy (G) | [batch1: no-gamma logit rms, gain]")
for j in range(32):
    extra = "" if j < 16 else "  | %.2f %.2f" % (rms_lin1[j-16], lg_lin1[j-16])
    print("%2d %-6s | %.2f  %.2f | %s | %.2f%s" % (j, kinds[j], rms[j], lg[j], ratio[j], gg[j,1]/gp[j,1], extra))
print("corr(logit gain, contrast ratio G) = %.2f ; corr(logit rms, |log ratio G|) = %.2f ; corr(logit gain, mean ratio) = %.2f" % (np.corrcoef(lg, ratio[:32,1])[0,1], np.corrcoef(rms, np.abs(np.log(ratio[:32,1])))[0,1], np.corrcoef(lg, ratio[:32].mean(1))[0,1]))
print("batch1: full rms %.3f, no-gamma rms %.3f ; agreement no-gamma %d/16" % (np.sqrt((rms[16:]**2).mean()), np.sqrt((rms_lin1**2).mean()), (lin1.argmax(1)==src[16:].argmax(1)).sum()))
print("contrast ratio over all 80 images: mean %s, min %s, max %s" % (ratio.mean(0), ratio.min(0), ratio.max(0)))
