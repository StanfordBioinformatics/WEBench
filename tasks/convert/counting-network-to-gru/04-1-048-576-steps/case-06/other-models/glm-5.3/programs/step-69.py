# WHY: The counter law verified perfectly before. Re-run the full verification
# with the h41 comparison using the same c law (not min).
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
maxerr = 0.0; badstep=[]
for i in range(k):
    g='A'; c=0.0; h36=0.0; h0=0.0
    pp = 0.0
    m1prev=0.0; p1prev=0.0
    h39_prev=0.0; h25_prev=0.0
    for t in range(T):
        x0,x1,x2 = X[i,t]
        ns = Ttab[(g,(int(x0),int(x1)))]
        inc = 1.0 if grp[ns] in ('A','C') else 0.0
        c_new = inc if c==85 else c+inc
        pulse = 1.0 if c_new==85 else 0.0
        m2 = m1prev; p2 = p1prev
        h39 = 8.0*m2*pp
        h25 = 8.0*p2*pp
        h36_new = max(h36 + 0.5*h39_prev - 4.0*pp, 0.0)
        h0_new  = max(h0 + h25_prev/16.0 - 0.5*pp, 0.0)
        e = max(abs(h36_new - S[i,t,36]), abs(h0_new - S[i,t,0]))
        e = max(e, abs(8*pulse - S[i,t,32]), abs(8*c_new - S[i,t,41]))
        e = max(e, abs(h39 - S[i,t,39]), abs(h25 - S[i,t,25]))
        ho = [u for u in units if S[i,t,u]>0]
        if ho and ho[0]!=ns: e = max(e, 1.0)
        if abs(S[i,t,ns]-scale[ns])>1e-9: e = max(e, 1.0)
        if e > 1e-9 and len(badstep)<5: badstep.append((i,t,e,h36_new,S[i,t,36],h0_new,S[i,t,0],h39,S[i,t,39]))
        maxerr = max(maxerr, e)
        h39_prev=h39; h25_prev=h25
        h36=h36_new; h0=h0_new
        m1prev=max(-x2,0.0); p1prev=max(x2,0.0)
        pp=pulse; g=grp[ns]; c=c_new
print("max semantic error:", maxerr)
print("first bad steps:", badstep)
