# WHY: Write a complete standalone simulator of the decoded mechanism (using only the inputs), verify it reproduces all 4 outputs exactly on all dumped data, and save the simulator for GRU design.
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
        # state (all "after step t" values; init as before step 1)
        w_prev = None  # wire after previous step
        C=0.0; P_prev=0.0; R1=0.0; R2=0.0; R3=0.0; R4=0.0; par=0.0
        posb = np.zeros(8); negb = np.zeros(9)  # buffers: posb[j] = pos(t-j); shift right each step
        # SMH registers (loaded at step 2 from step-1 value)
        r13 = 0.0; r35 = 0.0; h1=0.0; h32=0.0
        h36 = 0.0625  # h36 after step 1 = 0.0625 (constant)
        for t in range(1,T+1):
            x = X[s,t-1]
            # 1) automaton
            key = ('+' if x[0]>0 else '-') + ('+' if x[1]>0 else '-')
            w = startmap[key] if w_prev is None else table[(w_prev, key)]
            # 2) delay buffers: push current pos/neg
            posb[1:] = posb[:-1]; posb[0] = max(x[2],0)
            negb[1:] = negb[:-1]; negb[0] = max(-x[2],0)
            # 3) counter: C[t] = relu(C[t-1] + m'(w_prev) - 139 P_prev); P[t]=relu(...-138)
            base = C + (cntgrp[w_prev] if w_prev else 0.0) - 139*P_prev
            C = max(0.0, base); P = max(0.0, base-138)
            # 4) registers (use P_prev = pulse at t-1)
            n7 = negb[7]; n8 = negb[8]; p6 = posb[6]; p7 = posb[7]
            g_prev = gate3[w_prev] if w_prev else 1.0
            newR1 = max(0.0, 4*P_prev + 4*n7 - 4)
            newR2 = max(0.0, 0.25*P_prev + p7 - 0.25)
            newR3 = max(0.0, 4*R1 + R3 - 8*P_prev)
            newR4 = max(0.0, 32*R2 + R4 - 4*P_prev)
            R1,R2,R3,R4 = newR1,newR2,newR3,newR4
            # 5) SMH (loaded once at step 2): r13[2] = relu(8*neg(1)/16 + 8*0.0625 - 0.5) = relu(-x2(1)/2+0.5)...
            # r13 = relu(8*negb[0](prev) ...) -- careful: use negb BEFORE push? h13[t] uses h20[t-1] = neg(t-1)/16
            # we handle below after computing out
            # 6) outputs
            # out0
            out0 = wireconst0[w] - P
            # out1 = 0.5 + 0.5*(2P) - 0.09375*(16*p7) - 8 R2 + 0.1875*(8*n7) - 0.25 R4 + 0.5 R1 + 0.125 R3
            out1 = 0.5 + P - 1.5*p7 - 8*R2 + 1.5*n7 - 0.25*R4 + 0.5*R1 + 0.125*R3
            # out2 = 1 + 0.5 h1 - 4 r13 - 4 R2 - 4 r35 + h32 - 0.125 R4 + 0.25 R1 + 0.0625 R3
            out2 = 1 + 0.5*h1 - 4*r13 - 4*R2 - 4*r35 + h32 - 0.125*R4 + 0.25*R1 + 0.0625*R3
            # out3 = 0.5 - 3 h3 + 8 R2 - 0.5 R1 + 0.09375 h39 + 0.25 R4 - 0.125 R3
            h3 = 0.5*g_prev*n8
            h39 = max(0.0, 16*p7 - 16*(1 if w_prev in ('v31','v44') else 0)*0 )  # placeholder; h39 = relu(h18[t-1]-16qD[t-1])
            # h39 needs h18[t-1] = 16 pos(t-1-7) and qD[t-1]
            h18_prev = 16*posb[8]  # pos(t-8)? careful
            qD_prev = 1.0 if (w_prev2 in ('v31','v44')) else 0.0
            out3 = 0.5 - 3*h3 + 8*R2 - 0.5*R1 + 0.09375*max(0.0,h18_prev-16*qD_prev) + 0.25*R4 - 0.125*R3
            Y[s,t-1] = [out0,out1,out2,out3]
            # update SMH / h1 / h32 / parity / pulse for next step
            P_prev = P; w_prev2 = w_prev; w_prev = w
        # end for t
    return Y
# We need to fix details; run and check
Ysim = simulate(X)
print("max err per out:", np.abs(Ysim-Y).max(axis=(0,1)))
