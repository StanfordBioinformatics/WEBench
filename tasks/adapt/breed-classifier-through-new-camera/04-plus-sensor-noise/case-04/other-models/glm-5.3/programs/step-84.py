# WHY: Offline diagnosis on the 48-image set: per-image linear-restoration RMSE (camera-spec inversion only, no network), correlation with the disagreement pattern (already measured), and comparison of the exact-inverse error. This tells me whether improving the restoration further would help or whether failures are inherent.
import numpy as np, importlib.util
spec = importlib.util.spec_from_file_location('design','/work/design.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d0 = np.load('/work/_public.npz')
C_avg = np.load('/work/C_avg.npy')
Y = np.load('/work/eval48_cam.npy').reshape(48,3,64,64)
P = np.load('/work/eval48_photo.npy').reshape(48,3,64,64)
Xt = m.taps_of(Y); Zt = m.taps_of(P)[:45]
st = np.load('/work/design_state.npz')
Sxx = st['Sxx']; Sxz = st['Sxz']
Nrm = Sxx[45,45]; EX = Sxx[:45,45]/Nrm; EZ = Sxz[45,:]/Nrm
mhat = C_avg[:,45] + C_avg[:,:45]@EX
bc = C_avg[:,45] + EZ - mhat
rest = (C_avg[:,:45]@Xt[:45] + bc[:,None])            # [45, 48*1024]
rest = rest.reshape(45,48,1024)
Zr = Zt.reshape(45,48,1024)
rmse_img = np.sqrt(((rest-Zr)**2).mean(axis=(0,2)))
print('per-image restoration RMSE: mean %.3f, min %.3f, max %.3f' % (rmse_img.mean(), rmse_img.min(), rmse_img.max()))
sa = np.concatenate([np.argmax(np.load('/work/pass_%d.npz'%p)['source__outputs'],1) for p in (20,21,22)])
ca = np.concatenate([np.argmax(np.load('/work/pass_%d.npz'%p)['cand8_avg__outputs'],1) for p in (23,24,25)])
dis = sa!=ca
print('mean RMSE agree: %.3f   disagree: %.3f' % (rmse_img[~dis].mean(), rmse_img[dis].mean()))
fams = ['normal']*14+['broad']*10+['breed']*14+['closeup']*10
for fm in ['normal','broad','breed','closeup']:
    sel = np.array([f==fm for f in fams])
    print('%-8s n=%2d  agreement %d  mean RMSE %.3f' % (fm, sel.sum(), (~dis[sel]).sum(), rmse_img[sel].mean()))
# brightness dependence
pmean = P.mean(axis=(1,2,3))
print('brightness of disagreements: %.3f vs agreements: %.3f' % (pmean[dis].mean(), pmean[~dis].mean()))
print('corr(rmse, brightness): %.3f' % np.corrcoef(rmse_img, pmean)[0,1])
