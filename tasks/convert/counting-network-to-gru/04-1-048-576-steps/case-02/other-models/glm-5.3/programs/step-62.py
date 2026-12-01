# WHY: Build a clean standalone simulator with explicit delay buffers, verify it reproduces all 4 outputs exactly on all dumped data.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,_ = X.shape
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
wireconst0 = {'v4':0,'v5':1,'v6':0,'v16':0,'v22':0,'v23':1,'v26':-3,'v28':0,'v31':-1,'v37':0,'v40':1,'v41':-3,'v42':1,'v44':-1,'v45':1,'v49':1}
gate3 = {'v4':1,'v5':1,'v6':1,'v16':1,'v22':1,'v23':1,'v26':1,'v28':1,'v31':0,'v37':1,'v40':1,'v41':1,'v42':1,'v44':0,'v45':1,'v49':1}
def simulate(X):
    k,T,_ = X.shape
    Y = np.zeros((k,T,4))
    for s in range(k):
        w_prev=None; C=0.0; P_prev=0.0
        R1=0.0; R2=0.0; R3=0.0; R4=0.0
        posb = [0.0]*9  # posb[j] = pos(t-j) for current step t (after push)
        negb = [0.0]*10 # negb[j] = neg(t-j)
        r13=0.0; r35=0.0; h1=0.0; h32=0.0
        neg_prev = 0.0  # neg(t-1) before push
        for t in range(1,T+1):
            x = X[s,t-1]
            key = ('+' if x[0]>0 else '-') + ('+' if x[1]>0 else '-')
            w = startmap[key] if w_prev is None else table[(w_prev,key)]
            p0 = max(x[2],0.0); n0 = max(-x[2],0.0)
            posb = [p0] + posb[:-1]
            negb = [n0] + negb[:-1]
            base = C + (cntgrp[w_prev] if w_prev else 0.0) - 139*P_prev
            C = max(0.0,base); P = max(0.0,base-138)
            # registers use pulse from previous step (P_prev) and delays
            newR1 = max(0.0, 4*P_prev + 4*negb[7] - 4)   # neg(t-7)? -> verify: R1[t]=relu(4P[t-1]+4neg[i-7]-4) with i=t-1 => neg(t-7)
            newR2 = max(0.0, 0.25*P_prev + posb[7] - 0.25)
            newR3 = max(0.0, 4*R1 + R3 - 8*P_prev)
            newR4 = max(0.0, 32*R2 + R4 - 4*P_prev)
            # SMH: r13 (load once at step 2): r13 = relu(8*neg(t-1)/16 + 0.5 - 0.5) using neg of step 1
            if t==2:
                r13 = max(0.0, neg_prev*8.0/16.0 + 0.5 - 0.5)
                # actually: h13[2] = relu(8*h20[1] + 8*h36[1] - 0.5) where h20[1]=neg(1)/16, h36[1]=0.0625
                r13 = max(0.0, 8*(neg_prev/16.0) + 8*0.0625 - 0.5)
                r35 = r13  # h35[t]=relu(h13[t-1]+h35[t-1]-8*h36[t-1]) -> at t=3 it's r13; keep r35=r13 from t>=3
            elif t>2:
                r35 = max(0.0, r13 + r35 - 8*0.0)
            # h32/h1: h32[2] = relu(0.25*pos(1)*8/... ) -- from dump: h32[1](dump idx1 = step2) = 0.25*h11[step1] + 32*h36[step1] - 2
            # h11[step1] = 8*pos(1); h36[step1]=0.0625
            # We'll compute using posb[1] = pos(t-1)
            if t==2:
                h32 = max(0.0, 0.25*8*posb[1] + 32*0.0625 - 2.0)
                h1 = max(0.0, 0*h1 + 2*0.0 - 64*0.0625)  # = 0
            elif t>2:
                h1 = max(0.0, h1 + 2*h32 - 64*0.0)
                h32 = max(0.0, 0.25*8*posb[1] + 32*0.0 - 2.0)
            # h3: uses gate of w_prev and neg(t-8)
            g = gate3[w_prev] if w_prev else 1.0
            h3 = 0.5*g*negb[8]
            # h39 = relu(16*pos(t-8)... careful: h39[i]=relu(h18[i-1]-16qD[i-1]); h18[i-1]=16*pos(input (i-1)+1-7)=16*pos(t-8)
            h39 = max(0.0, 16*posb[8] - 16*(1.0 if (w_prev2 in ('v31','v44')) else 0.0)) if t>1 else 0.0
            out0 = wireconst0[w] - P
            out1 = 0.5 + P - 1.5*posb[7] - 8*R2 + 1.5*negb[7] - 0.25*R4 + 0.5*R1 + 0.125*R3
            out2 = 1 + 0.5*h1 - 4*r13 - 4*R2 - 4*r35 + h32 - 0.125*R4 + 0.25*R1 + 0.0625*R3
            out3 = 0.5 - 3*h3 + 8*R2 - 0.5*R1 + 0.09375*h39 + 0.25*R4 - 0.125*R3
            Y[s,t-1] = [out0,out1,out2,out3]
            neg_prev = n0
            P_prev = P
            w_prev2 = w_prev if t>1 else None
            w_prev = w
    return Y
Ysim = simulate(X)
print("max err per out:", np.abs(Ysim-Y).max(axis=(0,1)))
