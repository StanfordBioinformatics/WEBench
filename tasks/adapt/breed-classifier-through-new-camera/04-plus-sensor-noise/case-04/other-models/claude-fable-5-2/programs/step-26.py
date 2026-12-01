# WHY: Relate per-image logit error of cand2_vm (EXECUTE passes 12 and 14 vs source passes 1 and 13) to simple properties of the synthetic photographs (mean brightness, dark/bright fractions, contrast), to find the failure mode. Only EXECUTE outputs and the photographs are analysed; no network is run.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=190)
S = np.load('/work/synth.npz'); photos = S['photos']; kinds = S['kinds']
src = np.concatenate([np.load('/work/pass_1.npz')['source__outputs'], np.load('/work/pass_13.npz')['source__outputs']])
out = np.concatenate([np.load('/work/pass_12.npz')['cand2_vm__outputs'], np.load('/work/pass_14.npz')['cand2_vm__outputs']])
pred = src.argmax(1); agree = out.argmax(1)==pred
err = out-src; errc = err-err.mean(1,keepdims=True)
rms = np.sqrt((errc**2).mean(1))
ms = np.array([src[j,pred[j]]-np.max(np.delete(src[j],pred[j])) for j in range(32)])
mc = np.array([out[j,pred[j]]-np.max(np.delete(out[j],pred[j])) for j in range(32)])
gainfit = np.array([ (out[j]-out[j].mean())@(src[j]-src[j].mean())/((src[j]-src[j].mean())@(src[j]-src[j].mean())) for j in range(32)])
P = photos[:32]
lum = P.mean(1)
print("idx kind  agree  srcpred candpred  rms_err  src_margin cand_margin  logit_gain | mean_lum  frac<0.15  frac>0.85  std_lum  meanR meanG meanB")
for j in range(32):
    print("%2d %-6s %d   %2d %2d   %.2f   %5.2f %5.2f   %.2f | %.3f  %.2f  %.2f  %.3f  %.2f %.2f %.2f" % (j, kinds[j], agree[j], pred[j], out[j].argmax(), rms[j], ms[j], mc[j], gainfit[j], lum[j].mean(), (lum[j]<0.15).mean(), (lum[j]>0.85).mean(), lum[j].std(), P[j,0].mean(), P[j,1].mean(), P[j,2].mean()))
feats = {'mean_lum': lum.mean((1,2)), 'frac_dark': (lum<0.15).mean((1,2)), 'frac_bright': (lum>0.85).mean((1,2)), 'std_lum': lum.std((1,2)), 'src_logit_norm': np.sqrt(((src-src.mean(1,keepdims=True))**2).mean(1))}
for k,v in feats.items():
    print("corr(rms_err, %s) = %.2f ; corr(logit_gain, %s) = %.2f" % (k, np.corrcoef(rms, v)[0,1], k, np.corrcoef(gainfit, v)[0,1]))
print("agreement: batch0 %d/16, batch1 %d/16; overall rms centred err %.3f" % (agree[:16].sum(), agree[16:].sum(), np.sqrt((errc**2).mean())))
