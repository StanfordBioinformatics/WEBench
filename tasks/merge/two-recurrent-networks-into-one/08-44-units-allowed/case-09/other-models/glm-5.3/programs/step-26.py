# WHY: Assemble merged GRU v1: A-core (16), B-core (14), 14-unit linear emulator of the shared
# 16-dim backbone (balanced truncation under the law, state scaled by 1/S so tanh is in its
# linear regime), core rows reading the emulator via S*Dred.
import numpy as np
L = np.load("/work/reduction14.npz")
D = dict(np.load("/work/srcs.npz"))
M14,B14,d14,Dred = L["M14"],L["B14"],L["d14"],L["Dred"]
M16,B16,d16,Dsig = L["M16"],L["B16"],L["d16"],L["Dsig"]
H=64
sig=lambda u: 0.5*(1+np.tanh(u/2))
coreA=np.where(np.linalg.norm(D["A_W_ih"][:H],axis=1)>0)[0]
coreB=np.where(np.linalg.norm(D["B_W_ih"][:H],axis=1)>0)[0]
bbA=np.where(np.linalg.norm(D["A_W_ih"][:H],axis=1)==0)[0]
bbB=np.where(np.linalg.norm(D["B_W_ih"][:H],axis=1)==0)[0]
# choose scale S via linear MC (my own linear system)
rng=np.random.default_rng(5)
def law_inputs(rng,T):
    X=np.zeros((T,8))
    for ch in range(3):
        t=0
        while t<T:
            Lg=int(rng.integers(8,49)); v=int(rng.integers(-64,65))/64.
            X[t:min(t+Lg,T),ch]=v; t+=Lg
    for ch in range(3,6):
        k=int(rng.integers(16,65)); X[:,ch]=rng.integers(-k,k+1,T)/64.
    t=0
    while t<T:
        if rng.random()<1/24:
            dd=int(rng.integers(1,4)); k=int(rng.integers(32,65)); a=k/64.*(1 if rng.random()<.5 else -1)
            c7=a if rng.random()<.5 else (-a if rng.random()<.5 else 0.)
            X[t:min(t+dd,T),6]=a; X[t:min(t+dd,T),7]=c7; t+=dd
        else: t+=1
    return X
qmax=0.0
for s in range(30):
    X=law_inputs(rng,256); q=np.zeros(14)
    for t in range(256):
        q=M14@q+B14@X[t]+d14; qmax=max(qmax,np.abs(q).max())
print("max |q14| over MC:", qmax)
S=1.0
while (np.abs(M14).sum(1).max()*qmax/S + np.abs(B14).sum(1).max()/S + np.abs(d14).max()/S) > 1e-4:
    S*=2
print("chosen S =", S, " max|S*Dred| =", S*np.abs(Dred).max())
SD=S*Dred
Wih=np.zeros((132,8)); bih=np.zeros(132); Whh=np.zeros((132,44)); bhh=np.zeros(132); V=np.zeros((8,44)); c=np.zeros(8)
Aw,Ab,Ah,Abh,AV,Ac=D["A_W_ih"],D["A_b_ih"],D["A_W_hh"],D["A_b_hh"],D["A_V"],D["A_c"]
Bw,Bb,Bh,Bbh,BV,Bc=D["B_W_ih"],D["B_b_ih"],D["B_W_hh"],D["B_b_hh"],D["B_V"],D["B_c"]
Wih[0:16]=Aw[:H][coreA]; Wih[16:30]=Bw[:H][coreB]
bih[0:16]=Ab[:H][coreA]; bih[16:30]=Bb[:H][coreB]; bih[30:44]=100.0
Whh[0:16,0:16]=Ah[:H][np.ix_(coreA,coreA)]; Whh[0:16,30:44]=SD[0:16]
Whh[16:30,16:30]=Bh[:H][np.ix_(coreB,coreB)]; Whh[16:30,30:44]=SD[52:66]
bhh[0:16]=Abh[:H][coreA]; bhh[16:30]=Bbh[:H][coreB]; bhh[30:44]=0.0
Wih[44:60]=Aw[H:2*H][coreA]; Wih[60:74]=Bw[H:2*H][coreB]
bih[44:60]=Ab[H:2*H][coreA]; bih[60:74]=Bb[H:2*H][coreB]; bih[74:88]=-100.0
Whh[44:60,0:16]=Ah[H:2*H][np.ix_(coreA,coreA)]; Whh[44:60,30:44]=SD[16:32]
Whh[60:74,16:30]=Bh[H:2*H][np.ix_(coreB,coreB)]; Whh[60:74,30:44]=SD[66:80]
bhh[44:60]=Abh[H:2*H][coreA]; bhh[60:74]=Bbh[H:2*H][coreB]; bhh[74:88]=0.0
Wih[88:104]=Aw[2*H:][coreA]; Wih[104:118]=Bw[2*H:][coreB]; Wih[118:132]=B14/S
bih[88:104]=Ab[2*H:][coreA]; bih[104:118]=Bb[2*H:][coreB]; bih[118:132]=d14/S
Whh[88:104,0:16]=Ah[2*H:][np.ix_(coreA,coreA)]; Whh[88:104,30:44]=SD[32:48]
Whh[104:118,16:30]=Bh[2*H:][np.ix_(coreB,coreB)]; Whh[104:118,30:44]=SD[80:94]
Whh[118:132,30:44]=M14
bhh[88:104]=Abh[2*H:][coreA]; bhh[104:118]=Bbh[2*H:][coreB]; bhh[118:132]=0.0
V[0:4,0:16]=AV[:,coreA]; V[0:4,30:44]=SD[48:52]
V[4:8,16:30]=BV[:,coreB]; V[4:8,30:44]=SD[94:98]
c[0:4]=Ac; c[4:8]=Bc
print("max abs:", np.abs(Wih).max(), np.abs(Whh).max(), np.abs(V).max(), np.abs(bih).max(), np.abs(bhh).max())
print("all finite:", np.all(np.isfinite(Wih))&np.all(np.isfinite(Whh))&np.all(np.isfinite(V)))
np.savez("/work/answer.npz", W_ih=Wih, W_hh=Whh, b_ih=bih, b_hh=bhh, V=V, c=c)
print("saved /work/answer.npz  (S=%g)"%S)
