# WHY: Build the final standalone simulator with all verified rules and confirm exact reproduction of all 4 outputs on all dumped data.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,_ = X.shape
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
        w_prev=None; C=0.0; Pm2=0.0  # Pm2 = pulse at step t-1
        R1=0.0; R2=0.0; R3=0.0; R4=0.0
        posb = np.zeros(10); negb = np.zeros(11)  # posb[j]=pos(t-j)
        h1=0.0; h32=0.0; r13=0.0; r35=0.0
        pos_prev=0.0; neg_prev=0.0
        h36_prev = 0.0625  # h36 after step 1
        for t in range(1,T+1):
            x = X[s,t-1]
            key = ('+' if x[0]>0 else '-') + ('+' if x[1]>0 else '-')
            w = startmap[key] if w_prev is None else table[(w_prev,key)]
            p0=max(x[2],0.0); n0=max(-x[2],0.0)
            posb = np.concatenate([[p0],posb[:-1]])
            negb = np.concatenate([[n0],negb[:-1]])
            base = C + (cntgrp[w_prev] if w_prev else 0.0) - 139*Pm2
            C = max(0.0,base); P = max(0.0,base-138)
            # registers (raw h12 = 2*P)
            newR1 = max(0.0, 2*Pm2 + 4*negb[7] - 4)          # 4*P[i-1]+4neg[i-7]-4 with P=h12/2 -> 2*Pm2
            newR2 = max(0.0, 0.25*Pm2 + 0.25*posb[7] - 0.25) # 0.125*h12[i-1]+0.25pos[i-7]-0.25
            newR3 = max(0.0, 4*R1 + R3 - 8*Pm2)
            newR4 = max(0.0, 32*R2 + R4 - 8*Pm2)
            # h3 (uses gate of w_prev and neg(t-9))
            g = gate3[w_prev] if w_prev else 1.0
            h3 = 0.5*g*negb[9]
            # h39 (uses pos(t-9), wire of t-1)
            qD_prev = 1.0 if (w_prev in ('v31','v44')) else 0.0
            h39 = max(0.0, 16*posb[9] - 16*qD_prev)
            # SMH r13: loaded at step 2 from step-1 values: r13 = relu(8*neg(1)/16 + 8*0.0625 - 0.5)
            if t==2:
                r13 = max(0.0, neg_prev/2.0 + 0.0)  # 8*(neg_prev/16)+8*0.0625-0.5 = neg_prev/2 + 0
            # r35
            if t>=3:
                r35 = max(0.0, r13 + r35)  # -8*h36[i-1]=0 for i-1>=1
            # h32/h1
            if t==2:
                h32 = max(0.0, 2*pos_prev + 32*0.0625 - 2.0)
                h1 = 0.0
            elif t>2:
                h1 = max(0.0, h1 + 2*h32)
                h32 = max(0.0, 2*pos_prev - 2.0)
            R1,R2,R3,R4 = newR1,newR2,newR3,newR4
            out0 = wireconst0[w] - P
            out1 = 0.5 + P - 1.5*posb[8] - 8*R2 + 1.5*negb[8] - 0.25*R4 + 0.5*R1 + 0.125*R3
            out2 = 1 + 0.5*h1 - 4*r13 - 4*R2 - 4*r35 + h32 - 0.125*R4 + 0.25*R1 + 0.0625*R3
            out3 = 0.5 - 3*h3 + 8*R2 - 0.5*R1 + 0.09375*h39 + 0.25*R4 - 0.125*R3
            Y[s,t-1] = [out0,out1,out2,out3]
            pos_prev=p0; neg_prev=n0; Pm2=P; w_prev=w
    return Y
Ysim = simulate(X)
err = np.abs(Ysim-Y)
print("max err per out:", err.max(axis=(0,1)))
print("overall:", err.max())
