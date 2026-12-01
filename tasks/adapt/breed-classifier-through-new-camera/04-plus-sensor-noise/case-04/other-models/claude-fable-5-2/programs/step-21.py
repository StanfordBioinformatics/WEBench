# WHY: Analyse saved EXECUTE results on batch 0 for all candidates so far (agreement, centred RMS logit error, systematic shift), and check the numerical accuracy of the quadrature behind the LMMSE inverse (compare 96 vs 192 Gauss-Hermite nodes). Only EXECUTE outputs and camera/prior equations are used; no network is run.
import numpy as np, sys, time
sys.path.insert(0,'/work'); import camlib
np.set_printoptions(precision=3, suppress=True, linewidth=170)
src = np.load('/work/pass_1.npz')['source__outputs']; pred = src.argmax(1)
ms = np.array([src[j,pred[j]]-np.max(np.delete(src[j],pred[j])) for j in range(16)])
def report(name, out):
    agree = out.argmax(1)==pred; err = out-src; errc = err-err.mean(1,keepdims=True)
    m = np.array([out[j,pred[j]]-np.max(np.delete(out[j],pred[j])) for j in range(len(out))])
    sh = errc.mean(0); resid = errc-sh
    print("%-18s agree %2d/16  rms centred err %.3f (class-shift rms %.3f, resid %.3f)  rms margin change %.3f  mean margin %.2f  min %.2f | pets rms %.3f leaves rms %.3f" % (name, agree.sum(), np.sqrt((errc**2).mean()), np.sqrt((sh**2).mean()), np.sqrt((resid**2).mean()), np.sqrt(((m-ms)**2).mean()), m.mean(), m.min(), np.sqrt((errc[:10]**2).mean()), np.sqrt((errc[10:]**2).mean())))
tags = {2:'cam',3:'cam',4:'v (no gamma)',5:'u (no gamma,no noise)',6:'cam',7:'cam',8:'cam noise-free',9:'v (no gamma)',10:'cam',11:'cam'}
for i in range(2,12):
    d = np.load('/work/pass_%d.npz'%i); k = d.files[0]
    report(k.replace('__outputs','')+' | '+tags[i], d[k])
# numerical accuracy of the LMMSE inverse
prior = camlib.default_prior()
t = time.time(); R1 = camlib.lmmse_inverse(W, prior, nz=96); t1 = time.time()-t
t = time.time(); R2 = camlib.lmmse_inverse(W, prior, nz=192); t2 = time.time()-t
for k in ['Cyy','Cpy','Cpp','A']:
    print("%s: max abs diff 96 vs 192 nodes: %.2e (max abs %.2f)" % (k, np.abs(R1[k]-R2[k]).max(), np.abs(R2[k]).max()))
w1 = np.asarray(W['conv1_w']).reshape(32,-1)
d1 = w1@R1['A']; d2 = w1@R2['A']
print("conv1' weights: rel diff %.3e ; times %.1fs %.1fs" % (np.linalg.norm(d1-d2)/np.linalg.norm(d2), t1, t2))
J = np.block([[R2['Cpp'], R2['Cpy']],[R2['Cpy'].T, R2['Cyy']]])
print("min eig of joint covariance (192 nodes): %.2e ; (96 nodes): %.2e" % (np.linalg.eigvalsh(J).min(), np.linalg.eigvalsh(np.block([[R1['Cpp'], R1['Cpy']],[R1['Cpy'].T, R1['Cyy']]])).min()))
