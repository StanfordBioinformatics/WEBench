
import numpy as np
st = np.load('/work/design_state.npz')
Sxx = st['Sxx']; Sxz = st['Sxz']; Szz = st['Szz']; Sxzb = st['Sxzb']; Szbzb = st['Szbzb']
C_ls = st['C_ls']; C_ana = st['C_ana']
N = Sxx[45,45]
Sxxn = Sxx/N; Sxzn = Sxz/N; Szzn = Szz/N; Sxzbn = Sxzb/N; Szbzbn = Szbzb/N
EX = Sxxn[:45,45].copy()
EZ = Sxzn[45,:].copy()
EZb = Sxzbn[45,:].copy()
SigmaX = Sxxn[:45,:45] - np.outer(EX,EX)
varZ = np.clip(np.diag(Szzn) - EZ**2, 1e-9, None)
varZb = np.clip(np.diag(Szbzbn) - EZb**2, 1e-9, None)
print('N =', N)
print('EX[:3]', EX[:3].round(4), 'EZ[:3]', EZ[:3].round(4), 'EZb[:3]', EZb[:3].round(4))
print('varZ[:3]', varZ[:3].round(4), 'varZb[:3]', varZb[:3].round(4))
print('C_ls const col max', np.abs(C_ls[:,45]).max(), 'C_ana const col max', np.abs(C_ana[:,45]).max())

d0 = np.load('/work/_public.npz')
S = np.asarray(d0['conv1_w'],float).reshape(32,45); Sb = np.asarray(d0['conv1_b'],float)
base = {k: np.asarray(d0[k],float) for k in ['conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']}
for lam in [0.0,0.25,0.5,0.75,1.0]:
    for mode in ['m','v']:
        if mode=='v' and lam not in (0.0,0.5,1.0):
            continue
        C = (1-lam)*C_ana + lam*C_ls
        mhat = C[:,45] + C[:,:45]@EX
        mu = (1-lam)*EZb + lam*EZ
        if mode=='m':
            g = np.ones(45)
        else:
            vhat = np.clip(np.einsum('ij,jk,ik->i', C[:,:45], SigmaX, C[:,:45]), 1e-9, None)
            tgt = (1-lam)*varZb + lam*varZ
            g = np.clip(np.sqrt(tgt/vhat), 0.5, 3.0)
            mu = g*mu
        Wc = g[:,None]*C[:,:45]
        bc = g*C[:,45] + mu - g*mhat
        W1 = S@Wc; b1 = Sb + S@bc
        np.savez('/work/cand2_l%.2f_%s.npz'%(lam,mode), conv1_w=W1.reshape(32,3,3,5), conv1_b=b1, **base)
        print('cand2_l%.2f_%s saved, |w|max %.3f |b|max %.3f'%(lam,mode,np.abs(W1).max(),np.abs(b1).max()))
