# WHY: Implement and validate vectorized SeedSequence/PCG64 arithmetic for a weight-derived seed-provenance test.
import numpy as np, runpy, time
from pathlib import Path
helper=r'''
import numpy as np
MASK32=np.uint64(0xffffffff)
MLO=np.uint64(0x4385df649fccf645)
MHI=np.uint64(0x2360ed051fc65da4)
def seed_words(roots):
    roots=np.asarray(roots,dtype=np.uint32)
    pool=np.empty((4,len(roots)),dtype=np.uint32)
    hc=0x43b0d7e5
    def hm(v):
        nonlocal hc
        x=np.asarray(v,dtype=np.uint32)^np.uint32(hc)
        hc=(hc*0x931e8875)&0xffffffff
        x=x*np.uint32(hc)
        return x^(x>>16)
    for i in range(4):
        pool[i]=hm(roots if i==0 else np.zeros(len(roots),np.uint32))
    for i in range(4):
        for j in range(4):
            if i!=j:
                y=hm(pool[i])
                v=np.uint32(0xca01f9dd)*pool[j]-np.uint32(0x4973f715)*y
                pool[j]=v^(v>>16)
    hc=0x8b51f9dd
    words=np.empty((8,len(roots)),dtype=np.uint32)
    for i in range(8):
        v=pool[i%4]^np.uint32(hc)
        hc=(hc*0x58f38ded)&0xffffffff
        v=v*np.uint32(hc)
        words[i]=v^(v>>16)
    return words
def step(lo,hi,il,ih):
    a=lo&MASK32;b=lo>>np.uint64(32)
    p=a*np.uint64(0x9fccf645)
    t=b*np.uint64(0x9fccf645)+(p>>np.uint64(32))
    w=(t&MASK32)+a*np.uint64(0x4385df64)
    upper=b*np.uint64(0x4385df64)+(t>>np.uint64(32))+(w>>np.uint64(32))
    product=lo*MLO
    nl=product+il
    nh=hi*MLO+lo*MHI+upper+ih+(nl<product).astype(np.uint64)
    return nl,nh
def init(roots):
    w=seed_words(roots).astype(np.uint64)
    v=w[0::2]|(w[1::2]<<np.uint64(32))
    il=(v[3]<<np.uint64(1))|np.uint64(1)
    ih=(v[2]<<np.uint64(1))|(v[3]>>np.uint64(63))
    lo=il+v[1]
    hi=ih+v[0]+(lo<il).astype(np.uint64)
    lo,hi=step(lo,hi,il,ih)
    return lo,hi,il,ih
def output(lo,hi):
    r=hi>>np.uint64(58)
    v=hi^lo
    return (v>>r)|(v<<((np.uint64(64)-r)&np.uint64(63)))
def raw_words(roots,n64):
    lo,hi,il,ih=init(roots)
    out=[]
    for _ in range(n64):
        lo,hi=step(lo,hi,il,ih)
        v=output(lo,hi)
        out.extend([(v&MASK32).astype(np.uint32),(v>>np.uint64(32)).astype(np.uint32)])
    return np.asarray(out)
'''
Path("/work/pcg_vector.py").write_text(helper)
exec(helper)
roots=[0,1,42,159145073,4294967295]
words=seed_words(roots)
lo,hi,il,ih=init(roots)
for j,root in enumerate(roots):
    ref=np.random.PCG64(root)
    st=ref.state["state"]
    state=int(lo[j])+(int(hi[j])<<64)
    inc=int(il[j])+(int(ih[j])<<64)
    expected_words=np.random.SeedSequence(root).generate_state(8)
    actual=raw_words([root],8)[:,0]
    expected=ref.random_raw(8).view(np.uint32)
    print("Root",root,"SeedSequence exact",np.array_equal(words[:,j],expected_words),
          "state exact",state==st["state"],"increment exact",inc==st["inc"],
          "raw output exact",np.array_equal(actual,expected))
    assert np.array_equal(words[:,j],expected_words)
    assert state==st["state"] and inc==st["inc"]
    assert np.array_equal(actual,expected)
positions={"integer":[],"float":[]}
for root in range(1000):
    baseline=np.random.default_rng(root).bit_generator.random_raw(32).view(np.uint32)
    for coin in positions:
        r=np.random.default_rng(root)
        r.choice(7,4,replace=False)
        if coin=="integer":r.integers(2,size=4)
        else:r.random(4)
        nxt=int(r.integers(2**32))
        positions[coin].append(int(np.flatnonzero(baseline==nxt)[0]))
print("Raw-word positions after subset selection:",
      {k:dict(zip(*np.unique(v,return_counts=True))) for k,v in positions.items()})
start=time.time()
for base in range(0,2_000_000,32768):
    raw_words(np.arange(base,min(base+32768,2_000_000),dtype=np.uint32),6)
print("Two-million-root six-output benchmark seconds:",round(time.time()-start,2))
