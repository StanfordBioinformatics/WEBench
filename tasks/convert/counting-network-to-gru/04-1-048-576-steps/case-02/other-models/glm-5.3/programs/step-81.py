# WHY: Build the final GRU: wires 0-15, C=16, P=17, S-chain 19-27 (lags 0-8), sigma-chain 28-36, M=37, R1..R4=38-41, h3=42, h39=43, T2=44. Sharp gates (Kg=120), counter scale 5e-5 with Kc=50, register scales to bound tanh drift.
import numpy as np
Hn = 51
wires = ['v4','v5','v6','v16','v22','v23','v26','v28','v31','v37','v40','v41','v42','v44','v45','v49']
prod = {'v45':(1,'++'),'v22':(1,'+-'),'v40':(1,'-+'),'v41':(1,'--'),
        'v49':(2,'++'),'v4':(2,'+-'),'v16':(2,'-+'),'v31':(2,'--'),
        'v26':(3,'++'),'v6':(3,'+-'),'v44':(3,'-+'),'v37':(3,'--'),
        'v28':(4,'++'),'v23':(4,'+-'),'v42':(4,'-+'),'v5':(4,'--')}
grp_members = {1:['v4','v6','v16','v22','v28','v37','v45'], 2:['v5','v23','v40','v42','v49'],
               3:['v26','v41'], 4:['v31','v44']}
cntgrp = ['v4','v5','v6','v16','v22','v23','v28','v37','v40','v42','v45','v49']
classcf = {'++':(0.5,0.5), '+-':(0.5,-0.5), '-+':(-0.5,0.5), '--':(-0.5,-0.5)}
startw = {'v49','v4','v16','v31'}
Kg = 120.0; Kc = 50.0
gC = 5e-5; gS = 1e-3; gM = 1e-3; gR = 1e-3; g3 = 1e-3; g39 = 2e-4; gR34 = 2e-5
ON = 120.0; BIG = 20.0
IDX = {w:i for i,w in enumerate(wires)}
iC, iP = 16, 17
iS = lambda j: 19+j   # j=0..8 -> x2 lag j
iG = lambda j: 28+j   # j=0..8 -> sign lag j
iM, iR1, iR2, iR3, iR4, iH3, iH39, iT2 = 37, 38, 39, 40, 41, 42, 43, 44
W_ih = np.zeros((3*Hn,3)); b_ih = np.zeros(3*Hn)
W_hh = np.zeros((3*Hn,Hn)); b_hh = np.zeros(3*Hn)
def gate(j, wir_x, bi, whr, bh):
    W_ih[j]=wir_x; b_ih[j]=bi; W_hh[j]=whr; b_hh[j]=bh
def zgate(j, wir_x, bi, whr, bh):
    W_ih[j+Hn]=wir_x; b_ih[j+Hn]=bi; W_hh[j+Hn]=whr; b_hh[j+Hn]=bh
def ngate(j, win, binn, whn, bhn):
    W_ih[j+2*Hn]=win; b_ih[j+2*Hn]=binn; W_hh[j+2*Hn]=whn; b_hh[j+2*Hn]=bhn
# default z: always write (z=0)
for j in range(Hn):
    b_ih[j+Hn] = -BIG
# wire units
for wi,w in enumerate(wires):
    g,cls = prod[w]
    wir_x = np.zeros(3); wir_x[0]=Kg*classcf[cls][0]; wir_x[1]=Kg*classcf[cls][1]
    bi = -1.5*Kg
    whr = np.zeros(Hn)
    for m in grp_members[g]: whr[IDX[m]] += Kg
    bh = 0.0
    if w in startw:
        # bonus (1 - sum wires)
        bh += Kg
        for jj in range(16): whr[jj] -= Kg
    gate(wi, wir_x, bi, whr, bh)
    ngate(wi, np.zeros(3), 0.0, np.zeros(Hn), BIG)
# counter C
gate(iC, np.zeros(3), ON, np.zeros(Hn), 0.0)
whn = np.zeros(Hn); whn[iC]=1.0
for w in cntgrp: whn[IDX[w]] += gC
whn[iP] = -139*gC
ngate(iC, np.zeros(3), 0.0, whn, 0.0)
# pulse P
whr = np.zeros(Hn); whr[iC] = Kc/gC
for w in cntgrp: whr[IDX[w]] += Kc
whr[iP] = -139*Kc
gate(iP, np.zeros(3), 0.0, whr, -137.5*Kc)
ngate(iP, np.zeros(3), 0.0, np.zeros(Hn), BIG)
# T2 = [t>=2]
whr = np.zeros(Hn)
for jj in range(16): whr[jj] += Kg
gate(iT2, np.zeros(3), -0.5*Kg, whr, 0.0)
ngate(iT2, np.zeros(3), 0.0, np.zeros(Hn), BIG)
# S chain (lags 0..8)
for j in range(9):
    gate(iS(j), np.zeros(3), ON, np.zeros(Hn), 0.0)
    if j==0:
        ngate(iS(0), np.array([0,0,gS]), 0.0, np.zeros(Hn), 0.0)
    else:
        whn = np.zeros(Hn); whn[iS(j-1)] = 1.0
        ngate(iS(j), np.zeros(3), 0.0, whn, 0.0)
# sigma chain (lags 0..8)
for j in range(9):
    gate(iG(j), np.zeros(3), ON, np.zeros(Hn), 0.0)
    if j==0:
        ngate(iG(0), np.array([0,0,2560.0]), 0.0, np.zeros(Hn), 0.0)
    else:
        whn = np.zeros(Hn); whn[iG(j-1)] = 20.0
        ngate(iG(j), np.zeros(3), 0.0, whn, 0.0)
# M: copy of S_1 (unit 19) at t=2 only; hold otherwise
whr = np.zeros(Hn)
for jj in range(16): whr[jj] += Kg
whr[iT2] = -Kg
gate(iM, np.zeros(3), -1.0*Kg, whr, 0.0)
whn = np.zeros(Hn); whn[iS(0)] = 1.0
ngate(iM, np.zeros(3), 0.0, whn, 0.0)
whz = np.zeros(Hn)
for jj in range(16): whz[jj] -= Kg
whz[iT2] += Kg
zgate(iM, np.zeros(3), 0.5*Kg, whz, 0.0)
# R1 = 4*Neg(t-7)*P(t-1): r=[P=1 & sigma(lag7)=-1]; inner = -4*(gR/gS)*h_S(lag7)
whr = np.zeros(Hn); whr[iP]=Kg; whr[iG(7)]=-Kg/2
gate(iR1, np.zeros(3), -Kg, whr, 0.0)   # b = Kg*(0.5-1.5) = -Kg
whn = np.zeros(Hn); whn[iS(7)] = -4*gR/gS
ngate(iR1, np.zeros(3), 0.0, whn, 0.0)
# R2 = 0.25*Pos(t-7)*P(t-1)
whr = np.zeros(Hn); whr[iP]=Kg; whr[iG(7)]=Kg/2
gate(iR2, np.zeros(3), -Kg, whr, 0.0)
whn = np.zeros(Hn); whn[iS(7)] = 0.25*gR/gS
ngate(iR2, np.zeros(3), 0.0, whn, 0.0)
# R3 = [P(t-1)=0]*(R3 + 4*R1); store at gR34; always write
whr = np.zeros(Hn); whr[iP] = -Kg
gate(iR3, np.zeros(3), 0.5*Kg, whr, 0.0)
whn = np.zeros(Hn); whn[iR3]=1.0; whn[iR1]=4*gR34/gR
ngate(iR3, np.zeros(3), 0.0, whn, 0.0)
# R4 = [P(t-1)=0]*(R4 + 32*R2); store at gR34
whr = np.zeros(Hn); whr[iP] = -Kg
gate(iR4, np.zeros(3), 0.5*Kg, whr, 0.0)
whn = np.zeros(Hn); whn[iR4]=1.0; whn[iR2]=32*gR34/gR
ngate(iR4, np.zeros(3), 0.0, whn, 0.0)
# h3 = 0.5*g*Neg(t-8); g=1-(w31+w44); r=[g=1 & sigma(lag8)=-1]
whr = np.zeros(Hn); whr[IDX['v31']]=-Kg; whr[IDX['v44']]=-Kg; whr[iG(8)]=-Kg/2
gate(iH3, np.zeros(3), 0.0, whr, 0.0)   # b = Kg*(1+0.5-1.5)=0
whn = np.zeros(Hn); whn[iS(8)] = -0.5*g3/gS
ngate(iH3, np.zeros(3), 0.0, whn, 0.0)
# h39 = 16*Pos(t-8)*(1-qD); r=[qD=0 & sigma(lag8)=+1]
whr = np.zeros(Hn); whr[IDX['v31']]=-Kg; whr[IDX['v44']]=-Kg; whr[iG(8)]=Kg/2
gate(iH39, np.zeros(3), 0.0, whr, 0.0)
whn = np.zeros(Hn); whn[iS(8)] = 16*g39/gS
ngate(iH39, np.zeros(3), 0.0, whn, 0.0)
# spare units 45..50
for j in range(45,51):
    gate(j, np.zeros(3), ON, np.zeros(Hn), 0.0)
    ngate(j, np.zeros(3), 0.0, np.zeros(Hn), 0.0)
    zgate(j, np.zeros(3), -BIG, np.zeros(Hn), 0.0)
# outputs
V = np.zeros((4,Hn)); c = np.array([-1.0,0.5,1.0,0.5])
wc0 = {'v4':0,'v5':1,'v6':0,'v16':0,'v22':0,'v23':1,'v26':-3,'v28':0,'v31':-1,'v37':0,'v40':1,'v41':-3,'v42':1,'v44':-1,'v45':1,'v49':1}
for w,val in wc0.items(): V[0,IDX[w]] = val
V[0,iP] = -1.0
V[1,iP] = 1.0; V[1,iS(7)] = -1.5/gS
V[1,iR2] += -8.0/gR; V[1,iR4] += -0.25/gR; V[1,iR1] += 0.5/gR; V[1,iR3] += 0.125/gR34
V[2,iM] = 2.0/gM
V[2,iR2] += -4.0/gR; V[2,iR4] += -0.125/gR; V[2,iR1] += 0.25/gR; V[2,iR3] += 0.0625/gR34
V[3,iH3] = -3.0/g3; V[3,iH39] = 0.09375/g39
V[3,iR2] += 8.0/gR; V[3,iR1] += -0.5/gR; V[3,iR4] += 0.25/gR; V[3,iR3] += -0.125/gR34
print("max|W_ih| %g max|W_hh| %g max|b| %g max|V| %g  cap %g" % (np.abs(W_ih).max(), np.abs(W_hh).max(), max(np.abs(b_ih).max(),np.abs(b_hh).max()), np.abs(V).max(), 2**20))
np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("saved; shapes:", W_ih.shape, W_hh.shape, b_ih.shape, b_hh.shape, V.shape, c.shape)
