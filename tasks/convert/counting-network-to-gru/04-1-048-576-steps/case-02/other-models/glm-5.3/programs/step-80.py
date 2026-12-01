# WHY: Construct the GRU (51 units) implementing the decoded machine: wires 0-15, C=16, P=17, T2=18, delay S 19-26, sign sigma 19-26 -> 27-34, M=35, R1..R4=36-39, h3=40, h39=41, spare 42-50. Then verify against the source on dumped inputs.
import numpy as np
Hn = 51
NW = 16
wires = ['v4','v5','v6','v16','v22','v23','v26','v28','v31','v37','v40','v41','v42','v44','v45','v49']
# producer of each wire: (group, class)
prod = {'v45':(1,'++'),'v22':(1,'+-'),'v40':(1,'-+'),'v41':(1,'--'),
        'v49':(2,'++'),'v4':(2,'+-'),'v16':(2,'-+'),'v31':(2,'--'),
        'v26':(3,'++'),'v6':(3,'+-'),'v44':(3,'-+'),'v37':(3,'--'),
        'v28':(4,'++'),'v23':(4,'+-'),'v42':(4,'-+'),'v5':(4,'--')}
grp_members = {1:['v4','v6','v16','v22','v28','v37','v45'], 2:['v5','v23','v40','v42','v49'],
               3:['v26','v41'], 4:['v31','v44']}
cntgrp = ['v4','v5','v6','v16','v22','v23','v28','v37','v40','v42','v45','v49']  # counting wires
# class linear forms: '++': (x0+x1)/2, '+-': (x0-x1)/2, '-+': (-x0+x1)/2, '--': (-x0-x1)/2
classcf = {'++':(0.5,0.5), '+-':(0.5,-0.5), '-+':(-0.5,0.5), '--':(-0.5,-0.5)}
startw = {'++':'v49','+-':'v4','-+':'v16','--':'v31'}
Kg = 40.0    # discrete gate sharpness
Kc = 50.0    # counter-threshold sharpness (coeff cap 2^20)
gC = 5e-5    # counter scale
gS = 1e-3    # delay value scale
gM = 1e-3    # SMH scale
gR = 1e-3    # register scale (R1: inner<=4*gR)
g3 = 1e-3    # h3 scale
g39 = 2e-4   # h39 scale
BIG = 20.0
IDX = {w: i for i,w in enumerate(wires)}
iC, iP, iT2 = 16, 17, 18
iS = lambda j: 19+j   # j=0..7 -> lag j+1
iG = lambda j: 27+j   # sign chain
iM, iR1, iR2, iR3, iR4, iH3, iH39 = 35, 36, 37, 38, 39, 40, 41
W_ih = np.zeros((3*Hn, 3)); b_ih = np.zeros(3*Hn)
W_hh = np.zeros((3*Hn, Hn)); b_hh = np.zeros(3*Hn)
def setr(j, wir_x, bi, whr, bh, win=np.zeros(3), binn=0.0):
    # rows j (reset), j+Hn (update z), j+2Hn (new)
    W_ih[j] = wir_x; b_ih[j] = bi
    W_ih[j+Hn] = np.zeros(3); b_ih[j+Hn] = -BIG   # z = sig(-20) = 0 always (write)
    W_hh[j] = whr; b_hh[j] = bh
    W_ih[j+2*Hn] = win; b_ih[j+2*Hn] = binn
    W_hh[j+2*Hn] = np.zeros(Hn); b_hh[j+2*Hn] = 0.0
def set_z_hold(j, whr_z, bh_z, wir_z=np.zeros(3), bi_z=0.0):
    # z gate: sig(W z + b) ; sets z-row
    W_ih[j+Hn] = wir_z; b_ih[j+Hn] = bi_z
    W_hh[j+Hn] = whr_z; b_hh[j+Hn] = bh_z
def set_n_inner(j, whn, bhn, win=np.zeros(3), binn=0.0):
    W_ih[j+2*Hn] = win; b_ih[j+2*Hn] = binn
    W_hh[j+2*Hn] = whn; b_hh[j+2*Hn] = bhn
# ---- wire units 0..15 ----
for wi, w in enumerate(wires):
    g, cls = prod[w]
    # r-gate: K*(g_i + class_c + start_bonus - 1.5); start_bonus = (1 - sum wires) if w in startw else 0
    wir_x = np.zeros(3); wir_x[0] = Kg*classcf[cls][0]; wir_x[1] = Kg*classcf[cls][1]
    bi = -1.5*Kg
    whr = np.zeros(Hn)
    for m in grp_members[g]: whr[IDX[m]] += Kg
    for jj in range(16): whr[jj] -= Kg   # (1 - sum wires) part... only for start wires
    bh = 0.0
    if w in startw.values():
        bh += Kg   # the +1 of (1-sum)
    else:
        whr[:16] = 0.0  # no bonus: remove the -sum term
        # need g_i + class - 1.5 only
        whr2 = np.zeros(Hn)
        for m in grp_members[g]: whr2[IDX[m]] += Kg
        whr[:16] = whr2[:16]
    setr(wi, wir_x, bi, whr, bh)
    # n = tanh(0 + r*(0 + 20))
    set_n_inner(wi, np.zeros(Hn), BIG)
# ---- counter C (unit 16) ----
# r = 1 always
setr(iC, np.zeros(3), BIG, np.zeros(Hn), 0.0)
# n = tanh(h_C + gC*m - 139*gC*P)
whn = np.zeros(Hn); whn[iC] = 1.0
for w in cntgrp: whn[IDX[w]] += gC
whn[iP] = -139*gC
set_n_inner(iC, whn, 0.0)
# ---- pulse P (unit 17) ----
# r = sig(Kc*(base - 137.5)); base = C + m - 139*P  (in true units)
wir_x = np.zeros(3); bi = 0.0
whr = np.zeros(Hn); whr[iC] = Kc/gC
for w in cntgrp: whr[IDX[w]] += Kc
whr[iP] = -139*Kc
bh = -137.5*Kc
setr(iP, wir_x, bi, whr, bh)
set_n_inner(iP, np.zeros(Hn), BIG)   # n = tanh(r*20)
# ---- T2 (unit 18): [t>=2] ----
# r = sig(Kg*(sum wires - 0.5)); n = tanh(r*20)
whr = np.zeros(Hn)
for jj in range(16): whr[jj] += Kg
setr(iT2, np.zeros(3), -0.5*Kg, whr, 0.0)
set_n_inner(iT2, np.zeros(Hn), BIG)
# ---- delay chain S_1..S_8 (units 19..26) ----
for j in range(8):
    # r = 1 always
    setr(iS(j), np.zeros(3), BIG, np.zeros(Hn), 0.0)
    if j == 0:
        # n = tanh(gS * x2)
        set_n_inner(iS(0), np.zeros(Hn), 0.0, np.array([0.0,0.0,gS]), 0.0)
    else:
        whn = np.zeros(Hn); whn[iS(j-1)] = 1.0
        set_n_inner(iS(j), whn, 0.0)
# ---- sign chain (units 27..34) ----
for j in range(8):
    setr(iG(j), np.zeros(3), BIG, np.zeros(Hn), 0.0)
    if j == 0:
        # n = tanh(Ksg * x2)
        set_n_inner(iG(0), np.zeros(Hn), 0.0, np.array([0.0,0.0,2560.0]), 0.0)
    else:
        whn = np.zeros(Hn); whn[iG(j-1)] = 20.0
        set_n_inner(iG(j), whn, 0.0)
# ---- M (unit 35): copy of S_1 at t=2, hold after ----
# r-gate: [t==2]: sig(Kg*(sumw - 0.5) + Kg*(0.5 - T2)) : t=2: sumw=1,T2=0 -> 20+20 ; t>=3: 20 + (0.5-1)*40 = 0 -> hmm need <0
# better: pre = Kg*(sumw + (0.5 - T2) - 1.0): t=2: 1+0.5-1 = 0.5 -> +20 ok; t=1: 0+0.5-1 = -0.5 -> -20; t>=3: 1+0.5-1... T2=1 -> 1-0.5-1 = -0.5 -> -20 ok
whr = np.zeros(Hn)
for jj in range(16): whr[jj] += Kg
whr[iT2] = -Kg
setr(iM, np.zeros(3), -1.0*Kg, whr, 0.0)
set_n_inner(iM, np.zeros(Hn), 0.0)  # placeholder; n = tanh(r*(h_S1*1)) -> set below
whn = np.zeros(Hn); whn[iS(0)] = 1.0
set_n_inner(iM, whn, 0.0)
# z-gate: hold (z=1) unless t==2: z = sig(-Kg*(sumw - T2 - 0.5)) : t=2: -(1-0-0.5)K = -20 -> 0 (write); t=1: - (0-0-0.5)Kg= +20 -> 1 (hold 0); t>=3: -(1-1-0.5)Kg = +20 -> 1 hold
whz = np.zeros(Hn)
for jj in range(16): whz[jj] -= Kg
whz[iT2] += Kg
set_z_hold(iM, whz, 0.5*Kg)
# ---- R1 (36): 4*Neg7*P(t-1); Neg7 = [sig7=-1]*(-S7) ----
# r = [P=1 and sigma7=-1]: Kg*(P + (1-sig7)/2 - 1.5)
whr = np.zeros(Hn); whr[iP] = Kg; whr[iG(6)] = -Kg/2
setr(iR1, np.zeros(3), Kg*(0.5-1.5), whr, 0.0)
# n = tanh(r * ( -4*gR/gS * h_S7 ))  (S7 = lag 7 = iS(6))
whn = np.zeros(Hn); whn[iS(6)] = -4*gR/gS
set_n_inner(iR1, whn, 0.0)
# z: write when pulse happened (P(t-1)=1) else hold? R1 = 4Neg7*P(t-1) - if P(t-1)=0, R1 = 0. Hold would keep old.
# R1 is nonzero only at pulse+1; at other steps must be 0. So always write (z=0): n = tanh(r*inner): r=0 -> n=0. GOOD.
# ---- R2 (37): 0.25*Pos7*P(t-1) ----
whr = np.zeros(Hn); whr[iP] = Kg; whr[iG(6)] = Kg/2
setr(iR2, np.zeros(3), Kg*(0.5-1.5), whr, 0.0)
whn = np.zeros(Hn); whn[iS(6)] = 0.25*gR/gS
set_n_inner(iR2, whn, 0.0)
# ---- R3 (38): [P(t-1)=0]*(R3 + 4*R1) ----
# r = [P=0]: sig(Kg*(0.5 - P))
whr = np.zeros(Hn); whr[iP] = -Kg
setr(iR3, np.zeros(3), 0.5*Kg, whr, 0.0)
# n = tanh(r*(h_R3 + (4*gR/gR)*h_R1)) -> scales: store R3 at gR too: inner = h_R3 + 4*h_R1
whn = np.zeros(Hn); whn[iR3] = 1.0; whn[iR1] = 4.0
set_n_inner(iR3, whn, 0.0)
# z: hold when R1(t-1)=0 and P(t-1)=0; write otherwise.
# write iff (P(t-1)=1) or (R1(t-1)>0). R1 stored h = gR*R1, R1 min positive = 4/128 = 1/32 -> h = gR/32
# z = sig(Kg*(0.5 - P - 32*h_R1/gR_scaled...)) careful: use coefficient on h_R1: need threshold between 0 and gR/32
whz = np.zeros(Hn); whz[iP] = -Kg; whz[iR1] = -Kg*32.0/gR
set_z_hold(iR3, whz, 0.5*Kg)
# ---- R4 (39): [P(t-1)=0]*(R4 + 32*R2) ----
whr = np.zeros(Hn); whr[iP] = -Kg
setr(iR4, np.zeros(3), 0.5*Kg, whr, 0.0)
whn = np.zeros(Hn); whn[iR4] = 1.0; whn[iR2] = 32.0
set_n_inner(iR4, whn, 0.0)
# z: hold when R2(t-1)=0 and P(t-1)=0; R2 min positive = 0.25/128 -> h = gR*0.25/128
whz = np.zeros(Hn); whz[iP] = -Kg; whz[iR2] = -Kg*128.0/(0.25*gR)*0.25  # threshold coef
whz[iR2] = -Kg/(0.25*gR/128)*0.25
set_z_hold(iR4, whz, 0.5*Kg)
# ---- h3 (40): 0.5*g*Neg8 ; g = 1 - (w31 + w44); Neg8 = [sig8=-1]*(-S8) ----
# r = [g=1 and sig8=-1]: Kg*( (1 - w31 - w44) + (1-sig8)/2 - 1.5 )
whr = np.zeros(Hn); whr[IDX['v31']] = -Kg; whr[IDX['v44']] = -Kg; whr[iG(7)] = -Kg/2
setr(iH3, np.zeros(3), Kg*(1.0+0.5-1.5), whr, 0.0)
whn = np.zeros(Hn); whn[iS(7)] = -0.5*g3/gS
set_n_inner(iH3, whn, 0.0)
# ---- h39 (41): 16*Pos8*(1-qD); qD = w31+w44 ----
# r = [qD=0 and sig8=+1]: Kg*((1 - w31 - w44) + (1+sig8)/2 - 1.5)
whr = np.zeros(Hn); whr[IDX['v31']] = -Kg; whr[IDX['v44']] = -Kg; whr[iG(7)] = Kg/2
setr(iH39, np.zeros(3), Kg*(1.0+0.5-1.5), whr, 0.0)
whn = np.zeros(Hn); whn[iS(7)] = 16*g39/gS
set_n_inner(iH39, whn, 0.0)
# ---- spare units 42..50: keep at 0 ----
for j in range(42,51):
    setr(j, np.zeros(3), BIG, np.zeros(Hn), 0.0)
    set_n_inner(j, np.zeros(Hn), 0.0)
    set_z_hold(j, np.zeros(Hn), 0.0)
# ---- output ----
V = np.zeros((4,Hn)); c = np.array([-1.0, 0.5, 1.0, 0.5])
wc0 = {'v4':0,'v5':1,'v6':0,'v16':0,'v22':0,'v23':1,'v26':-3,'v28':0,'v31':-1,'v37':0,'v40':1,'v41':-3,'v42':1,'v44':-1,'v45':1,'v49':1}
for w,val in wc0.items(): V[0, IDX[w]] = val
V[0, iP] = -1.0
# out1 = 0.5 + P - 1.5*x2(t-7) - 8R2 - 0.25R4 + 0.5R1 + 0.125R3
V[1, iP] = 1.0
V[1, iS(6)] = -1.5/gS
V[1, iR2] = -8.0/gR
V[1, iR4] = -0.25/gR
V[1, iR1] = 0.5/gR
V[1, iR3] = 0.125/gR
# out2 = 1 + 2*x2(1)*[t>=2] - 4R2 - 0.125R4 + 0.25R1 + 0.0625R3
V[2, iM] = 2.0/gM
V[2, iR2] += -4.0/gR
V[2, iR4] += -0.125/gR
V[2, iR1] += 0.25/gR
V[2, iR3] += 0.0625/gR
# out3 = 0.5 - 3h3 + 8R2 - 0.5R1 + 0.09375h39 + 0.25R4 - 0.125R3
V[3, iH3] = -3.0/g3
V[3, iR2] += 8.0/gR
V[3, iR1] += -0.5/gR
V[3, iH39] = 0.09375/g39
V[3, iR4] += 0.25/gR
V[3, iR3] += -0.125/gR
print("max |W_ih|:", np.abs(W_ih).max(), "max |W_hh|:", np.abs(W_hh).max(), "max|b|:", max(np.abs(b_ih).max(), np.abs(b_hh).max()), "max|V|:", np.abs(V).max())
np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("saved")
