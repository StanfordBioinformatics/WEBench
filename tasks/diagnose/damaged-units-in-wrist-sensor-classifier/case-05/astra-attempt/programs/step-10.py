# WHY: Form exact binary linear constraints on MT19937 state from untouched weight entries; no behavioral data are used.
import numpy as np, time, pickle
S=np.load("/work/source.npz"); C=S["W3"]
off3=4492
obs={}
for row in range(256):
    for col in (46,138):
        obs[off3+256*row+col]=int(round((C[row,col]+.0625)*2**27))
state=[[1<<(1+32*i+b) for b in range(32)] for i in range(624)]
basis={}; contradictions=0; t=time.time()
mask=0x9908b0df
def temper(a):
    a=[a[b]^(a[b+11] if b+11<32 else 0) for b in range(32)]
    a=[a[b]^(a[b-7] if b>=7 and ((0x9d2c5680>>b)&1) else 0) for b in range(32)]
    a=[a[b]^(a[b-15] if b>=15 and ((0xefc60000>>b)&1) else 0) for b in range(32)]
    return [a[b]^(a[b+18] if b+18<32 else 0) for b in range(32)]
def add(eq):
    global contradictions
    while eq>1:
        p=eq.bit_length()-1
        if p not in basis:
            basis[p]=eq
            return
        eq ^= basis[p]
    if eq:contradictions+=1
for n in range(max(obs)+1):
    i=n%624; a=state[i]; nxt=state[(i+1)%624]; back=state[(i+397)%624]
    state[i]=[back[b]^(nxt[b+1] if b<30 else a[31] if b==30 else 0)^
              (nxt[0] if (mask>>b)&1 else 0) for b in range(32)]
    if n in obs:
        out=temper(state[i]); val=obs[n]
        for b in range(24):add(out[b]^((val>>b)&1))
print("rank",len(basis),"contradictions",contradictions,
      "smallest pivot",min(basis),"seconds",time.time()-t)
print("pivots per 1024 bits",np.histogram(list(basis),bins=np.arange(0,20481,1024))[0])
with open("/work/mt_basis.pkl","wb") as f:pickle.dump(basis,f)
print("number of single-variable equations",sum(v.bit_count()<=2 for v in basis.values()))
