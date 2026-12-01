# WHY: Offline analysis (no network runs): compute logit-level fidelity (RMS deviation of the 12 logits
# vs the source's clean-image logits) for w04sx1 vs w04bc on sets A and F, from the saved pass files.
# Also compute the theoretically optimal gamma-residual mean E[r] for realistic photo contrast
# (sigma_v in 0.10-0.25, mu_v in 0.4-0.6, clipped to [0,1]) to size the bias correction.
import numpy as np
base = np.load('/work/base.npz')
gam = base['cam_gamma']

# --- logit fidelity from saved passes
passes = {}
for i in [1,2,9,10,13,14,15,12]:
    passes[i] = np.load('/work/pass_%d.npz' % i)
srcA = passes[1]['source__outputs']           # set A clean
w04sx1_A = passes[2]['cand_w04sx1__outputs']  # set A cam
w04bc_A  = passes[12]['cand_w04bc__outputs']
srcF = passes[13]['source__outputs']
w04sx1_F = passes[14]['cand_w04sx1__outputs']
w04bc_F  = passes[15]['cand_w04bc__outputs']
def rms(a, b): return np.sqrt(((np.asarray(a)-np.asarray(b))**2).mean())
print('set A (flat, sd_v~0.05): logit RMS dev  w04sx1 %.3f   w04bc %.3f' % (rms(w04sx1_A, srcA), rms(w04bc_A, srcA)))
print('set F (contrast, sd_v~0.145): logit RMS dev  w04sx1 %.3f   w04bc %.3f' % (rms(w04sx1_F, srcF), rms(w04bc_F, srcF)))
# argmax agreement recount
def am(x): return np.asarray(x).argmax(1)
print('A agreement: w04sx1 %d/16, w04bc %d/16' % ((am(w04sx1_A)==am(srcA)).sum(), (am(w04bc_A)==am(srcA)).sum()))
print('F agreement: w04sx1 %d/16, w04bc %d/16' % ((am(w04sx1_F)==am(srcF)).sum(), (am(w04bc_F)==am(srcF)).sum()))

# --- optimal E[r] and beta under realistic intensity models
vv = np.linspace(0.001, 0.999, 200001)
yp = 2*(2*vv[:,None])**gam[None,:] - 2
for sv in [0.05, 0.10, 0.15, 0.18, 0.20, 0.25]:
    for mu in [0.4, 0.5, 0.6]:
        wt = np.exp(-0.5*((vv-mu)/sv)**2); wt /= wt.sum()
        xp = 4*(vv-0.5)
        beta = (wt[:,None]*yp*xp[:,None]).sum(0)/((wt*xp**2).sum())
        r = yp - beta[None,:]*xp[:,None]
        Er = (wt[:,None]*r).sum(0)
        if mu == 0.5:
            print('sigma_v=%.2f mu=0.5: beta=%s E[r]=%s' % (sv, np.round(beta,4), np.round(Er,4)))
