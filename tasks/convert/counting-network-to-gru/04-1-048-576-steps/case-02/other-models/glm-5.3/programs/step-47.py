# WHY: Build the full state-machine model in GRU step convention (input t = 1..T; h holds values computed from inputs 1..t) and verify ALL FOUR outputs against the source on all dumped data.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
wnames = ['v4','v5','v6','v16','v22','v23','v26','v28','v31','v37','v40','v41','v42','v44','v45','v49']
table = {
 ('v4','--'):'v41',('v4','-+'):'v40',('v4','+-'):'v22',('v4','++'):'v45',
 ('v5','--'):'v31',('v5','-+'):'v16',('v5','+-'):'v4',('v5','++'):'v49',
 ('v6','--'):'v41',('v6','-+'):'v40',('v6','+-'):'v22',('v6','++'):'v45',
 ('v16','--'):'v41',('v16','-+'):'v40',('v16','+-'):'v22',('v16','++'):'v45',
 ('v22','--'):'v41',('v22','-+'):'v40',('v22','+-'):'v22',('v22','++'):'v45',
 ('v23','--'):'v31',('v23','-+'):'v16',('v23','+-'):'v4',('v23','++'):'v49',
 ('v26','--'):'v37',('v26','-+'):'v44',('v26','+-'):'v6',('v26','++'):'v26',
 ('v28','--'):'v41',('v28','-+'):'v40',('v28','+-'):'v22',('v28','++'):'v45',
 ('v31','--'):'v5',('v31','-+'):'v42',('v31','+-'):'v23',('v31','++'):'v28',
 ('v37','--'):'v41',('v37','-+'):'v40',('v37','+-'):'v22',('v37','++'):'v45',
 ('v40','--'):'v31',('v40','-+'):'v16',('v40','+-'):'v4',('v40','++'):'v49',
 ('v41','--'):'v37',('v41','-+'):'v44',('v41','+-'):'v6',('v41','++'):'v26',
 ('v42','--'):'v31',('v42','-+'):'v16',('v42','+-'):'v4',('v42','++'):'v49',
 ('v44','--'):'v5',('v44','-+'):'v42',('v44','+-'):'v23',('v44','++'):'v28',
 ('v45','--'):'v31',('v45','-+'):'v16',('v45','+-'):'v4',('v45','++'):'v49',
 ('v49','--'):'v31',('v49','-+'):'v16',('v49','+-'):'v4',('v49','++'):'v49',
}
startmap = {'++':'v49','+-':'v4','-+':'v16','--':'v31'}
cntgrp = {'v4':1,'v5':1,'v6':1,'v16':1,'v22':1,'v23':1,'v26':0,'v28':1,'v31':0,'v37':1,'v40':1,'v41':0,'v42':1,'v44':0,'v45':1,'v49':1}
gate = {'v4':1,'v5':1,'v6':1,'v16':1,'v22':1,'v23':1,'v26':1,'v28':1,'v31':0,'v37':1,'v40':1,'v41':1,'v42':1,'v44':0,'v45':1,'v49':1}  # gate g for h3
def key(a,b): return ('+' if a>0 else '-')+('+' if b>0 else '-')
# simulate: state after processing input t
Ysim = np.zeros((k,T,4)); OK=True
for s in range(k):
    # variables: wire w (canonical), C, P, neg buffer (last 9), pos buffer (last 8), R1..R4, par
    # buffers: buf[t] holds values computed at steps; we'll store arrays
    posv = np.zeros(T); negv = np.zeros(T)  # posv[t-1] = pos(t), etc
    for t in range(1,T+1): posv[t-1] = max(X[s,t-1,2],0); negv[t-1] = max(-X[s,t-1,2],0)
    w = startmap[key(X[s,0,0],X[s,0,1])]
    C = 0.0; P = 0.0
    R1=0.0; R2=0.0; R3=0.0; R4=0.0; par=0.0
    for t in range(1,T+1):
        # current values BEFORE update: wire[t-1] = w (wire after input t-1); for t=1, start map applied below
        if t==1:
            w = startmap[key(X[s,0,0],X[s,0,1])]
        else:
            w = table[(w, key(X[s,t-1,0],X[s,t-1,1]))]
        # counter update: C[t] = C[t-1] + m'[w[t-1]] - 139 P[t-1]; P[t] = max(0, C-138)
        # m' of previous wire: for t=1 prev wire is "none" -> C stays 0
        pw = None if t==1 else w_prev
        base = (C + (cntgrp[pw] if pw else 0.0)) - 139*P
        C = max(0.0, base); P = max(0.0, base - 138)
        # registers: R3[t] = relu(4 R1[t-1] + R3[t-1] - 8 P[t-1]); but P[t-1] is pulse that occurred at step t-1
        # We'll use P_prev (pulse at step t-1)
        # delay values: neg(t-8), pos(t-7), neg(t-7), pos(t-6), neg(t-6)
        nt8 = negv[t-9] if t>=9 else 0.0
        pt7 = posv[t-8] if t>=8 else 0.0
        nt7 = negv[t-8] if t>=8 else 0.0
        pt6 = posv[t-7] if t>=7 else 0.0
        nt6 = negv[t-7] if t>=7 else 0.0
        g_prev = gate[pw] if pw else 1.0
        newR1 = max(0.0, 4*P_prev + 4*nt6 - 4) if t>1 else 0.0
        newR2 = max(0.0, 0.25*P_prev + pt6 - 0.25) if t>1 else 0.0
        newR3 = max(0.0, 4*R1 + R3 - 8*P_prev) if t>1 else 0.0
        newR4 = max(0.0, 32*R2 + R4 - 4*P_prev) if t>1 else 0.0
        R1,R2,R3,R4 = newR1,newR2,newR3,newR4
        par = par + 8*P_prev if t>1 else 0.0
        # outputs (using values after step t)
        # out0 = -1 + sum(coef*canonical) + P + 8*h3(t)... wait: out0 = -1 + sum q*coef + P + 8*h3 where h3 uses shift(g)*neg(t-8)
        h39v = max(0.0, 16*pt7_prev_value if False else 0.0)
        Ysim[s,t-1,0] = 0.0  # placeholder, fill below
        Ysim[s,t-1,1] = 0.0
        Ysim[s,t-1,2] = 0.0
        Ysim[s,t-1,3] = 0.0
        P_prev = P
        w_prev = w
print("simulation framework built")
