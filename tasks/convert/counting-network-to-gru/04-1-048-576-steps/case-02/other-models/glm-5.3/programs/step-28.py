# WHY: Decode the SMH registers: for each pulse step, extract the delay-line value that each register (R1=u43, R2=u15, R3=u51, R4=u38) captured, and correlate with pulse parity (u27).
import numpy as np
d = np.load('/work/pass_1.npz'); H = d['source__state']; Y = d['source__outputs']
X = np.load('/work/inputs_rand8x512.npy')
k,T,n = H.shape
pulses = [(s,t) for s in range(k) for t in range(T) if H[s,t,12] != 0]
print("pulses:", len(pulses))
rows = []
for (s,t) in pulses:
    par = H[s,t,27]/16  # 0 or 1 (was set at pulse step)
    # candidate sampled values: delay line values at time t (available for sampling)
    vals = dict(A_pos = H[s,t,11], A_neg = 16*H[s,t,20],
                d7_pos = H[s,t,18], d7_neg = H[s,t,25],
                d5_pos = H[s,t,30], d5_neg = H[s,t,0],
                d2_pos = H[s,t,47], d2_neg = H[s,t,34])
    # register values AFTER pulse (t+1)
    nxt = {u: (H[s,t+1,u] if t+1<T else np.nan) for u in [43,15,51,38,3,39]}
    rows.append((s,t,par,vals,nxt))
    print("s%d t%d par=%g" % (s,t,par))
    print("   at pulse: Apos=%-8g Aneg=%-8g d7p=%-8g d7n=%-8g d5p=%-8g d5n=%-8g d2p=%-8g d2n=%-8g" % (vals['A_pos'],vals['A_neg'],vals['d7_pos'],vals['d7_neg'],vals['d5_pos'],vals['d5_neg'],vals['d2_pos'],vals['d2_neg']))
    print("   after: R1(43)=%-8g R2(15)=%-8g R3(51)=%-8g R4(38)=%-8g h3=%-8g h39=%-8g" % (nxt[43],nxt[15],nxt[51],nxt[38],nxt[3],nxt[39]))
    print("   x2[t-9..t]:", " ".join("%+.3f"%X[s,tt,2] for tt in range(max(0,t-9),t+1)))
    print("   after+2: R1=%-8g R2=%-8g R3=%-8g R4=%-8g" % ((H[s,t+2,43] if t+2<T else np.nan),(H[s,t+2,15] if t+2<T else np.nan),(H[s,t+2,51] if t+2<T else np.nan),(H[s,t+2,38] if t+2<T else np.nan)))
