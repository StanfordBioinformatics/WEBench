# WHY: Build candidates minimizing the weight-space objective: instead of matching all 45 photo taps, match only the 32 directions that the source conv1 reads (metric A = S^T S). This is the analytic solution of min E||S(xhat - z)||^2, computed purely from the photo-prior statistics and the camera spec. Also build variants that additionally match the second moments of the conv1 outputs. Pure weight algebra; no network run.
import numpy as np
st = np.load('/work/design_state.npz')
Sxx = st['Sxx']; Sxz = st['Sxz']; Szz = st['Szz']; Szbzb = st['Szbzb']; Sxzb = st['Sxzb']
C_ls = st['C_ls']; C_ana = st['C_ana']
N = Sxx[45,45]
Sxxn = Sxx/N; Sxzn = Sxz/N; Szzn = Szz/N; Sxzbn = Sxzb/N; Szbzbn = Szbzb/N
EX = Sxxn[:45,45].copy(); EZ = Sxzn[45,:].copy(); EZb = Sxzbn[45,:].copy()
SigmaX = Sxxn[:45,:45] - np.outer(EX,EX)
d0 = np.load('/work/_public.npz')
S = np.asarray(d0['conv1_w'],float).reshape(32,45); Sb = np.asarray(d0['conv1_b'],float)
base = {k: np.asarray(d0[k],float) for k in ['conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']}
A = S.T@S
# weighted LS: min_E||S(xhat-z)||^2 with xhat = C [x;1]
# equivalent to ridge in the A-metric: C_A = (A Sxx A + rI)^-1 ... use the normal equations on the projected objective
# Objective: tr( C Sxx C^T A ) - 2 tr( C Sxz A ) + tr( Szz A ), where C is [45,46]
# d/dC: 2 Sxx C^T A - 2 Sxz A = 0 -> C^T = Sxx^{-1} Sxz (independent of A!) if Sxx invertible
# => the weighted LS solution equals the unweighted one when Sxx is full-rank; verify numerically.
Cw = np.linalg.solve(Sxx + 1e-6*np.trace(Sxx)/46*np.eye(46), Sxz).T
print('weighted-LS equals unweighted (full-rank Sxx):', np.abs(Cw - C_ls).max())
# second-moment matching of conv1 outputs: match Cov(S xhat) to Cov(S z)
SigZ = Szzn - np.outer(EZ,EZ)
SigZb = Szbzbn - np.outer(EZb,EZb)
# candidate: xhat = C_ls x + bc with per-tap gain g chosen so Cov(S diag(g) C ...) matches... approximate via scaling W1
SigC_ls = C_ls[:,:45] @ SigmaX @ C_ls[:,:45].T
# per-tap gain to match target variance in photo space, then reproject
for name, tgt in [('photo', None), ('blurred', None)]:
    pass
g = np.clip(np.sqrt(np.clip(np.diag(SigZ),1e-9,None)/np.clip(np.diag(SigC_ls),1e-9,None)), 0.5, 3.0)
Wc = g[:,None]*C_ls[:,:45]
mhat = C_ls[:,45] + C_ls[:,:45]@EX
mu = g*EZ
bc = g*C_ls[:,45] + mu - g*mhat
W1 = S@Wc; b1 = Sb + S@bc
np.savez('/work/cand4_var.npz', conv1_w=W1.reshape(32,3,3,5), conv1_b=b1, **base)
print('cand4_var saved |w|max %.3f |b|max %.3f' % (np.abs(W1).max(), np.abs(b1).max()))
# also a candidate with gain g chosen to match conv1-output variance (projected), via scalar alpha on W1
Sc = S@C_ls[:,:45]
v1 = np.einsum('ij,jk,ik->i', Sc, SigmaX, Sc)  # conv1 output variance per channel
Zproj = S  # conv1 out on photos ~ S z + Sb
v0 = np.einsum('ij,jk,ik->i', S, SigZ, S)
alpha = np.sqrt(v0/v1)
W1a = (alpha[:,None]*S)@C_ls[:,:45]
b1a = Sb + (alpha[:,None]*S)@C_ls[:,45]
np.savez('/work/cand4_alpha.npz', conv1_w=W1a.reshape(32,3,3,5), conv1_b=b1a, **base)
print('cand4_alpha saved |w|max %.3f |b|max %.3f  alpha range [%.2f, %.2f]' % (np.abs(W1a).max(), np.abs(b1a).max(), alpha.min(), alpha.max()))
