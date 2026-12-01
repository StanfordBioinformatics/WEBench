# WHY: Look for what distinguishes images where the second-layer correction helped vs hurt (EXECUTE passes 12,14 vs 19,18): relate the change in logit error to colourfulness / edge density / brightness of the synthetic photographs. Only EXECUTE outputs and photographs are analysed.
import numpy as np, sys
sys.path.insert(0,'/work'); import camlib
np.set_printoptions(precision=2, suppress=True, linewidth=200)
S = np.load('/work/synth.npz'); photos = S['photos'][:32]; kinds = S['kinds'][:32]
src = np.concatenate([np.load('/work/pass_1.npz')['source__outputs'], np.load('/work/pass_13.npz')['source__outputs']])
vm = np.concatenate([np.load('/work/pass_12.npz')['cand2_vm__outputs'], np.load('/work/pass_14.npz')['cand2_vm__outputs']])
vk = np.concatenate([np.load('/work/pass_19.npz')['cand3_vmK__outputs'], np.load('/work/pass_18.npz')['cand3_vmK__outputs']])
def crms(o, s):
    e = o-s; e = e-e.mean(1,keepdims=True); return np.sqrt((e**2).mean(1))
r1, r2 = crms(vm, src), crms(vk, src)
xp = (photos-0.5)/0.25
prior = camlib.default_prior()
lam, U = np.linalg.eigh(prior['Sig_z']); order = np.argsort(lam)[::-1]; lam = lam[order]; U = U[:,order]
proj = np.einsum('ck,nchw->nkhw', U, xp - prior['mu_z'][None,:,None,None])/np.sqrt(lam)[None,:,None,None]   # whitened PCA coords per pixel
chroma = np.sqrt(proj[:,1]**2+proj[:,2]**2)
edge = np.sqrt(((xp[:,:,1:,:-1]-xp[:,:,:-1,:-1])**2 + (xp[:,:,:-1,1:]-xp[:,:,:-1,:-1])**2).sum(1))
feats = {'mean |pc2|': np.abs(proj[:,1]).mean((1,2)), 'mean |pc3|': np.abs(proj[:,2]).mean((1,2)), 'frac chroma>2': (chroma>2).mean((1,2)), 'frac chroma>3': (chroma>3).mean((1,2)),
         'mean lum pc1': proj[:,0].mean((1,2)), 'std lum pc1': proj[:,0].std((1,2)), 'edge density(>0.5)': (edge>0.5).mean((1,2)), 'mean edge': edge.mean((1,2)), 'frac clipped': ((photos<0.02)|(photos>0.98)).mean((1,2,3))}
print("idx kind rms_vm rms_vmK diff | " + " | ".join(feats.keys()))
for j in range(32):
    print("%2d %-6s %.2f %.2f %+.2f | " % (j, kinds[j], r1[j], r2[j], r2[j]-r1[j]) + " | ".join("%.2f" % feats[k][j] for k in feats))
d = r2-r1
for k,v_ in feats.items():
    print("corr(diff, %s) = %+.2f   corr(rms_vmK, .) = %+.2f   corr(rms_vm, .) = %+.2f" % (k, np.corrcoef(d, v_)[0,1], np.corrcoef(r2, v_)[0,1], np.corrcoef(r1, v_)[0,1]))
print("pets: mean feats", {k: round(float(v_[kinds=='pet'].mean()),2) for k,v_ in feats.items()})
print("leaves: mean feats", {k: round(float(v_[kinds=='leaves'].mean()),2) for k,v_ in feats.items()})
