# WHY: Piece B of design2.py: build candidates with corrected scaling. For each lambda, the restoration xhat = C_lambda @ [x;1] has mean m_lambda = C_lambda[:,45] + C_lambda[:,:45] @ EX; the desired mean is mu_lambda = (1-lambda) EZb + lambda EZ. The bias correction bc = C_lambda[:,45] + mu_lambda - m_lambda makes the restored taps have exactly the target mean; conv1_new = S @ Wc, bias = Sb + S @ bc. v-mode additionally rescales per-tap to match target variances. Pure weight algebra.
pieceB = r'''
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
'''
src = open('/work/design2.py').read() + pieceB
open('/work/design2.py','w').write(src)
s = open('/work/design2.py').read()
compile(s,'design2.py','exec')
print('pieceB appended OK, len', len(s))
