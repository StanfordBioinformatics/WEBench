# WHY: verify measured outputs of the final answer (pass 44) on 16 first-set probes against measured K7 outputs (pass 31) and source logits (pass 1); count tilt-induced prediction changes
import numpy as np
red = np.array(W['redirect']).astype(int)
pair_of = np.zeros(20,int)
for p,(s,t) in enumerate(red): pair_of[s]=p; pair_of[t]=p
A = np.load('/work/pass_44.npz')['answer__outputs']
Zs = np.load('/work/pass_1.npz')['source__outputs']
K7 = np.load('/work/pass_31.npz')['cand_K7__outputs']
dev = max(np.abs(A[:,t] - (K7[:,t] + 0.045*(Zs[:,t]-Zs[:,s]))).max() for s,t in red)
print('answer[t] - (K7[t] + 0.045*(z_t - z_s)): max abs dev %.2e' % dev)
pa = A.argmax(1); pk = K7.argmax(1)
print('answer predicted units:', pa, '| any redirected unit predicted:', bool(np.isin(pa, red[:,0]).any()))
print('predictions changed by tilt vs K7 on these 16 probes:', int((pair_of[pa]!=pair_of[pk]).sum()))
lse = np.stack([np.logaddexp(Zs[:,s],Zs[:,t]) for s,t in red],1)
print('agreement with source merged decision: answer %d/16, K7 %d/16' % ((pair_of[pa]==lse.argmax(1)).sum(), (pair_of[pk]==lse.argmax(1)).sum()))
f = np.load('/work/answer.npz')
print('answer file keys', f.files, f['new_fc2_w'].shape, f['new_fc2_b'].shape, f['new_fc2_w'].dtype, f['new_fc2_b'].dtype)
