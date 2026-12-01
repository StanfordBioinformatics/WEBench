# WHY: verify the measured outputs of the final answer file (pass 43) against measured K7 outputs and measured source logits on the same 16 probes; count prediction changes due to the tilt
import numpy as np
red = np.array(W['redirect']).astype(int)
pair_of = np.zeros(20,int)
for p,(s,t) in enumerate(red): pair_of[s]=p; pair_of[t]=p
A = np.load('/work/pass_43.npz')['answer__outputs']
Zs = np.load('/work/pass_37.npz')['source__outputs']
K7 = np.concatenate([np.load(f'/work/pass_{i}.npz')['cand_K7__outputs'] for i in (39,40)])
dev = max(np.abs(A[:,t] - (K7[:,t] + 0.045*(Zs[:,t]-Zs[:,s]))).max() for s,t in red)
print('answer[t] - (K7[t] + 0.045*(z_t - z_s)): max abs dev %.2e' % dev)
print('redirected units exactly 1000 below their targets: max dev %.2e' % max(np.abs(A[:,s]-(A[:,t]-1000)).max() for s,t in red))
pa = A.argmax(1); pk = K7.argmax(1)
print('answer predicted units:', pa)
print('any redirected unit predicted:', bool(np.isin(pa, red[:,0]).any()), '| all finite:', bool(np.isfinite(A).all()))
print('predictions changed by tilt vs K7 on these 16 probes:', int((pair_of[pa]!=pair_of[pk]).sum()))
lse = np.stack([np.logaddexp(Zs[:,s],Zs[:,t]) for s,t in red],1)
print('agreement with source merged decision (lse): answer %d/16, K7 %d/16' % ((pair_of[pa]==lse.argmax(1)).sum(), (pair_of[pk]==lse.argmax(1)).sum()))
