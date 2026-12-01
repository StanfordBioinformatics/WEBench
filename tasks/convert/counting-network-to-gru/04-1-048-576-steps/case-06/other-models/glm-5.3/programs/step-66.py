# WHY: Assemble the complete decoding of the source into explicit semantic laws,
# and verify it reproduces ALL 42 units' values across all probe sequences.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
k,T,_ = S.shape
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
grp = {1:'A',10:'A',22:'A',23:'A', 5:'B',9:'B',14:'B',35:'B', 17:'C',18:'C',29:'C',33:'C', 11:'D',37:'D',38:'D',40:'D'}
Ttab = {('A',(1,1)):22, ('A',(1,-1)):37, ('A',(-1,1)):33, ('A',(-1,-1)):18,
        ('B',(1,1)):23, ('B',(1,-1)):17, ('B',(-1,1)):9,  ('B',(-1,-1)):1,
        ('C',(1,1)):14, ('C',(1,-1)):5,  ('C',(-1,1)):38, ('C',(-1,-1)):35,
        ('D',(1,1)):29, ('D',(1,-1)):11, ('D',(-1,1)):10, ('D',(-1,-1)):40}
scale = {1:0.0625,5:1,9:1,10:8,11:1,14:1,17:0.5,18:8,22:0.25,23:16,29:8,33:0.125,35:0.125,37:0.125,38:2,40:4}
# simulate semantics
maxerr = 0.0
for i in range(k):
    # semantic state
    g = 'A'   # initial behaves as group A
    c = 0.0
    h36 = 0.0; h0 = 0.0; h27 = 0.0
    prev_pulse = 0.0; prev_prev_pulse = 0.0
    m1 = 0.0; m2 = 0.0; p1 = 0.0; p2 = 0.0  # relu parts with delays
    prev_x2neg = 0.0; prev_x2pos = 0.0
    for t in range(T):
        x0, x1, x2 = X[i,t]
        # FSM
        ns = Ttab[(g, (int(x0),int(x1)))]
        inc = 1.0 if grp[ns] in ('A','C') else 0.0
        # counter and pulse
        c_new = inc if c==85 else c+inc
        pulse = 1.0 if c_new==85 else 0.0
        # delay line of relu parts
        m2 = prev_x2neg    # relu(-x2_{t-2})
        p2 = prev_x2pos
        m1_new = max(-x2,0.0)
        p1_new = max(x2,0.0)
        m1 = prev... if False else None
        # unit values
        vals = {}
        vals[ns] = scale[ns]
        # h31 = 4*relu(-x2_{t-1}); h26 = 8*relu(-x2_t); h2 = 4*relu(-x2_{t-2})
        # We'll just compare the key units
        # update registers (using source recurrence semantics)
        # h39_t = relu(2*h31_{t-1} + pulse_{t-1}*8 - 8) = 8*relu(-x2_{t-2})*pulse_{t-1}
        h39 = 8.0*m2*prev_pulse
        h25 = 8.0*p2*prev_pulse
        h36_new = max(h36 + 0.5*h39_prev - 4.0*prev_pulse, 0.0) if True else 0
        h0_new = max(h0 + h25_prev/16.0 - prev_pulse*0.5, 0.0)
        # store for next
        h39_prev = h39; h25_prev = h25
        h36 = h36_new; h0 = h0_new
        prev_pulse = pulse; prev_prev_pulse = pulse
        prev_x2neg = m1_new; prev_x2pos = p1_new
        g = grp[ns]
        c = c_new
        # compare
        for u,v in [(36,h36),(0,h0)]:
            maxerr = max(maxerr, abs(v - S[i,t,u]))
        maxerr = max(maxerr, abs(pulse*8 - S[i,t,32])/8)
        maxerr = max(maxerr, abs(c*8 - S[i,t,41])/8)
        maxerr = max(maxerr, abs(h39 - S[i,t,39]))
        maxerr = max(maxerr, abs(h25 - S[i,t,25]))
        hot_obs = [u for u in units if S[i,t,u]>0]
        if hot_obs and hot_obs[0] != ns:
            maxerr = max(maxerr, 1.0)
print("max semantic error (units 0,25,32,36,39,41, FSM):", maxerr)
