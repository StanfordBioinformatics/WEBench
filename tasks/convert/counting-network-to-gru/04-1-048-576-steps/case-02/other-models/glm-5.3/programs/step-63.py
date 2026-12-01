# WHY: Fix out1/out2/out3 timing: test each delay/register lag variant systematically against the source outputs (dump), using my simulator structure with variant parameters.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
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
gate3 = {'v4':1,'v5':1,'v6':1,'v16':1,'v22':1,'v23':1,'v26':1,'v28':1,'v31':0,'v37':1,'v40':1,'v41':1,'v42':1,'v44':0,'v45':1,'v49':1}
def simulate(X, r1lag=7, r2lag=7, h39lag=8, r13on=True, out1lags=(7,7)):
    k,T,_ = X.shape
    Y = np.zeros((k,T,4))
    for s in range(k):
        w_prev=None; C=0.0; P_prev=0.0
        R1=0.0; R2=0.0; R3=0.0; R4=0.0
        posb = [0.0]*12; negb=[0.0]*12
        r13=0.0; r35=0.0; h1=0.0; h32=0.0; neg_prev=0.0; pos_prev=0.0
        for t in range(1,T+1):
            x = X[s,t-1]
            key = ('+' if x[0]>0 else '-') + ('+' if x[1]>0 else '-')
            w = startmap[key] if w_prev is None else table[(w_prev,key)]
            p0=max(x[2],0.0); n0=max(-x[2],0.0)
            posb=[p0]+posb[:-1]; negb=[n0]+negb[:-1]
            base = C + (cntgrp[w_prev] if w_prev else 0.0) - 139*P_prev
            C=max(0.0,base); P=max(0.0,base-138)
            newR1 = max(0.0, 4*P_prev + 4*negb[r1lag] - 4)
            newR2 = max(0.0, 0.25*P_prev + posb[r2lag] - 0.25)
            newR3 = max(0.0, 4*R1 + R3 - 8*P_prev)
            newR4 = max(0.0, 32*R2 + R4 - 4*P_prev)
            g = gate3[w_prev] if w_prev else 1.0
            h3 = 0.5*g*negb[8]
            if t==2:
                r13 = max(0.0, 8*(neg_prev/16.0) + 8*0.0625 - 0.5)
                r35 = 0.0
            if t>=3:
                r35 = max(0.0, r13 + r35 - 0.0)
            if t==2:
                h32 = max(0.0, 0.25*8*pos_prev + 32*0.0625 - 2.0)
                h1 = 0.0
            elif t>2:
                h1 = max(0.0, h1 + 2*h32)
                h32 = max(0.0, 2*pos_prev - 2.0)
            h39 = max(0.0, 16*posb[h39lag] - 16*(1.0 if (w_prev in ('v31','v44')) else 0.0)) if t>1 else 0.0
            R1,R2,R3,R4 = newR1,newR2,newR3,newR4
            out0 = wireconst0_of(w) - P
            out1 = 0.5 + P - 1.5*posb[out1lags[0]] - 8*R2 + 1.5*negb[out1lags[1]] - 0.25*R4 + 0.5*R1 + 0.125*R3
            out2 = 1 + 0.5*h1 - 4*r13 - 4*R2 - 4*r35 + h32 - 0.125*R4 + 0.25*R1 + 0.0625*R3
            out3 = 0.5 - 3*h3 + 8*R2 - 0.5*R1 + 0.09375*h39 + 0.25*R4 - 0.125*R3
            Y[s,t-1] = [out0,out1,out2,out3]
            neg_prev=n0; pos_prev=p0; P_prev=P; w_prev=w
    return Y
def wireconst0_of(w):
    return {'v4':0,'v5':1,'v6':0,'v16':0,'v22':0,'v23':1,'v26':-3,'v28':0,'v31':-1,'v37':0,'v40':1,'v41':-3,'v42':1,'v44':-1,'v45':1,'v49':1}[w]
# verify each output separately with the dump values substituted for state (i.e., use dumped H to test lag conventions)
# out1 from dump: out1 = 0.5 + 0.5*h12 - 0.09375*h18 + 0.1875*h25 - 0.25*h38 + 0.5*h43 + 0.125*h51 - 8*h15
# h18[i] = 16*pos(i+1-7) => at step t (i=t-1): pos(t-7) = posb[7]
out1_d = 0.5 + 0.5*H[:,:,12] - 0.09375*H[:,:,18] + 0.1875*H[:,:,25] - 0.25*H[:,:,38] + 0.5*H[:,:,43] + 0.125*H[:,:,51] - 8*H[:,:,15]
print("out1 from dump err:", np.abs(out1_d-Y[:,:,1]).max())
# So the issue is my reconstruction of h18/h25/h15/h38/h43/h51 in the sim. Check h18 in sim vs dump
# Let's run sim and compare intermediate states
Ysim = simulate(X)
print("sim err per out:", np.abs(Ysim-Y).max(axis=(0,1)))
