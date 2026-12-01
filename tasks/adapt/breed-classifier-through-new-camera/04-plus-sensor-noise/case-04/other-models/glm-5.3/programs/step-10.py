# WHY: Compose the restoration matrix C with the source conv1 weights algebraically (conv1_new[j] = sum_t C[j,t] * conv1_src[t], where t indexes the 45 (channel,u1,v1) taps plus the constant term absorbed into the bias). This yields candidate networks of exactly the source architecture; deeper layers stay identical to the source. Several variants (full LS restoration and convex mixtures with the source conv1) are saved for comparison.
import numpy as np
d = np.load('/work/_public.npz')
C = np.load('/work/C_lsq.npy')      # [46,46]
S = np.asarray(d['conv1_w'], float).reshape(32, 45)   # [32,45] source taps
Sb = np.asarray(d['conv1_b'], float)
for k in ['conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']:
    globals()[k] = np.asarray(d[k], float)
# new conv1 output channel j: out_j = sum_{t<45} [sum_r C[r,t]*S[j,r]] * X_t  + const
# where the restoration first maps X -> C X (per 45 photo taps r), then source conv1 reads restored taps.
Wnew = (S @ C[:45, :45])            # [32,45]
bnew = Sb + S @ C[:45, 45]          # bias: source bias + source taps times C's constant column
names = ['cand_full', 'cand_mix50', 'cand_mix75']
alphas = [1.0, 0.5, 0.75]
for name, al in zip(names, alphas):
    W1 = al*Wnew + (1-al)*S
    b1 = al*bnew + (1-al)*Sb
    np.savez('/work/%s.npz' % name,
        conv1_w=W1.reshape(32,3,3,5), conv1_b=b1,
        conv2_w=conv2_w, conv2_b=conv2_b, conv3_w=conv3_w, conv3_b=conv3_b,
        conv4_w=conv4_w, conv4_b=conv4_b, conv5_w=conv5_w, conv5_b=conv5_b,
        conv6_w=conv6_w, conv6_b=conv6_b, attn_q=attn_q, fc1_w=fc1_w, fc1_b=fc1_b,
        fc2_w=fc2_w, fc2_b=fc2_b)
    print(name, 'alpha', al, 'conv1_w max abs %.4f' % np.abs(W1).max())
print('saved candidates')
