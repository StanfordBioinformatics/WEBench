# WHY: Derive an exact linear PRNG signature test from untouched weights; inspect local compilation support.
import numpy as np,time,shutil
print("compiler",shutil.which("cc") or shutil.which("gcc"))
w=np.load("/work/source_weights.npz")
sig=np.rint((w["W3"][124]+.25)*2**25).astype(np.uint32)
index=36176+124*16
start=time.time()
# Each bit is a symbolic linear form in the 624*32 initial state bits.
state=[[1<<(32*i+b) for b in range(32)] for i in range(624)]
M=0x9908b0df
for block in range(index//624+1):
    for i in range(624):
        nxt=(i+1)%624
        # Standard in-place MT twist; indexing matches RandomState's generator.
        y=state[nxt][:31]+[state[i][31]]
        z=state[(i+397)%624]
        low=y[0]
        state[i]=[z[b] ^ (y[b+1] if b<31 else 0) ^ (low if (M>>b)&1 else 0) for b in range(32)]
v=state[index%624].copy()
for shift,mask,direction in [(11,0xffffffff,"right"),(7,0x9d2c5680,"left"),(15,0xefc60000,"left"),(18,0xffffffff,"right")]:
    old=v.copy()
    for b in range(32):
        k=b+shift if direction=="right" else b-shift
        v[b]=old[b] ^ (old[k] if 0<=k<32 and (mask>>b)&1 else 0)
masks=np.array([[(v[b]>>(32*i))&0xffffffff for i in range(624)] for b in range(24)],dtype=np.uint32)
print("seconds",time.time()-start,"nonzero support by bit",np.count_nonzero(masks,axis=1))
# Verify symbolic signatures against direct PRNG output for several seeds.
for seed in [0,1,42,987654321,4294967295]:
    rng=np.random.RandomState(seed)
    initial=rng.get_state()[1].astype(np.uint32)
    code=0
    for bit in range(24):
        fold=int(np.bitwise_xor.reduce(initial&masks[bit]))
        code |= ((fold.bit_count()&1)<<bit)
    direct=int(rng.randint(0,2**32,size=index+1,dtype=np.uint32)[-1]&0xffffff)
    print(seed,code,direct,"match",code==direct)
np.savez("/work/mt_linear_signature.npz",masks=masks,signature=sig,index=np.array(index))
