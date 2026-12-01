# WHY: Measurement block (weights only). Under the fine-tune, the fc1 update per member
# photo is (w_T - sum_a p_a w_a) (x) g; early in training p ~ e_breed so the u-space is
# -(w_b - w_T) = -d_b, and the accumulated g-space factor is the member breed's mean
# trunk feature mu_b (nonnegative, since g = attention-pooled ReLU features).
# Consequence: F1^T (w_T - m_hat) should contain a POSITIVE multiple of the member-mean
# mixture, i.e. be anomalously large-normed and nonneg-tilted versus the same projection
# for unaffected rows (controls). This both tests the model and provides the estimate
# of the g-space damage direction mu_hat per group.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load('/work/weights.npz')
F1 = D['fc1_w']; b1 = D['fc1_b']; W = D['fc2_w']; b2 = D['fc2_b']
una=[1,2,7,10]; mem=[0,4,5,6,8,11]; tgt=[3,9]
Tmap={0:9,4:3,5:9,6:9,8:3,11:3}
m = W.mean(0); mh = m/np.linalg.norm(m)
print("||m||=%.3f" % np.linalg.norm(m))
# projection directions: (w_a - m) for each a, normalized
G = {}
for a in range(12):
    v = W[a] - m
    G[a] = F1.T @ (v/np.linalg.norm(v))
print("\n||F1^T (w_a - m)/||.|||| , sum, frac_negative, dot_with_ones_hat:")
ones = np.ones(128)/np.sqrt(128)
for a in range(12):
    g = G[a]
    tag = 'una' if a in una else ('TGT' if a in tgt else 'mem')
    print("  %2d %s: norm=%.3f  sum=%+.3f  fracneg=%.3f  <g,1>/sqrt128=%+.3f" % (
        a, tag, np.linalg.norm(g), g.sum(), (g<0).mean(), g@ones))
# also raw row directions (w_a) for reference
print("\ncontrols (w_i - w_j) for unaffected pairs:")
ctrl=[(1,2),(1,7),(1,10),(2,7),(2,10),(7,10)]
for i,j in ctrl:
    v = W[i]-W[j]; g = F1.T@(v/np.linalg.norm(v))
    print("  (%2d,%2d): norm=%.3f sum=%+.3f fracneg=%.3f" % (i,j,np.linalg.norm(g),g.sum(),(g<0).mean()))
print("\nmembers (w_b - w_T):")
for b in mem:
    v = W[b]-W[Tmap[b]]; g = F1.T@(v/np.linalg.norm(v))
    print("  (%2d,%2d): norm=%.3f sum=%+.3f fracneg=%.3f" % (b,Tmap[b],np.linalg.norm(g),g.sum(),(g<0).mean()))
# nonneg parts
print("\nnonneg-part norms of gamma_a=(w_a - m):")
for a in range(12):
    gp = np.maximum(G[a],0)
    print("  %2d: ||pos||=%.3f  ||gamma||=%.3f  ratio=%.3f" % (a, np.linalg.norm(gp), np.linalg.norm(G[a]), np.linalg.norm(gp)/np.linalg.norm(G[a])))
# b1 anomaly along span{d_b} vs matched control spans
def proj_span(vec, basis):
    Q,_ = np.linalg.qr(basis.T)
    return Q@(Q.T@vec)
Dsp = np.stack([W[b]-W[Tmap[b]] for b in mem],1)  # 128x6
ctrl_span = np.stack([W[i]-W[j] for i,j in ctrl],1)
pd = proj_span(b1, Dsp); pc = proj_span(b1, ctrl_span)
print("\nb1: ||proj onto span{d_b}|| = %.4f ; ||proj onto ctrl span|| = %.4f ; ||b1||=%.4f" % (
    np.linalg.norm(pd), np.linalg.norm(pc), np.linalg.norm(b1)))
print("b1 span{d_b} coefficients (per d_b, least squares):")
Q,_ = np.linalg.qr(Dsp)
coef = np.linalg.lstsq(Dsp, b1, rcond=None)[0]
print("  ", coef.round(4), " residual norm %.4f" % np.linalg.norm(b1 - Dsp@coef))
Qc,_ = np.linalg.qr(ctrl_span)
coefc = np.linalg.lstsq(ctrl_span, b1, rcond=None)[0]
print("ctrl-span coefficients:", coefc.round(4), " residual %.4f" % np.linalg.norm(b1-ctrl_span@coefc))
# F1 span energies (careful accounting)
Ef_D = np.linalg.norm(proj_span(np.zeros(1), Dsp)) # dummy
def span_energy(Mat, basis):
    Q,_ = np.linalg.qr(basis.T)
    return np.linalg.norm(Q.T@Mat)**2
print("\nF1 energy in span{d_b}: %.3f ; in ctrl span: %.3f ; ||F1||^2=%.1f" % (
    span_energy(F1, Dsp), span_energy(F1, ctrl_span), np.linalg.norm(F1)**2))
# per-direction table for the deficit (members vs controls), plus group-mixture dir
print("\nper-direction ||F1^T u||:")
for b in mem:
    v = W[b]-W[Tmap[b]]
    print("  member %2d: %.3f" % (b, np.linalg.norm(F1.T@(v/np.linalg.norm(v)))))
for i,j in ctrl:
    v = W[i]-W[j]
    print("  ctrl (%2d,%2d): %.3f" % (i,j, np.linalg.norm(F1.T@(v/np.linalg.norm(v)))))
