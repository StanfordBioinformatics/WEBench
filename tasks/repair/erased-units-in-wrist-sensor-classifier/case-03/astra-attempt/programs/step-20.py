# WHY: Derive and benchmark an exact RNG fingerprint filter from an untouched weight row; this is integer algebra, not network execution.
import numpy as np, time, shutil, subprocess, ctypes
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
z=np.load("/work/weights.npz")
row=int(np.load("/work/init_dead_rows.npy")[0]); pos=36176+16*row
start=time.time()
# Symbolic MT19937 state: each bit is a GF(2) linear form in the seeded state bits.
state=[[1<<(32*i+b) for b in range(32)] for i in range(624)]
mb=[b for b in range(32) if (0x9908b0df>>b)&1]
for block in range(pos//624+1):
    for i in range(624):
        nxt=state[(i+1)%624]; cur=state[i]; other=state[(i+397)%624]
        low=nxt[0]
        yy=[other[b]^nxt[b+1] for b in range(30)]+[other[30]^cur[31],other[31]]
        for b in mb: yy[b]^=low
        state[i]=yy
bits=state[pos%624]
bits=[bits[b]^(bits[b+11] if b+11<32 else 0) for b in range(32)]
bits=[bits[b]^(bits[b-7] if b>=7 and ((0x9d2c5680>>b)&1) else 0) for b in range(32)]
bits=[bits[b]^(bits[b-15] if b>=15 and ((0xefc60000>>b)&1) else 0) for b in range(32)]
bits=[bits[b]^(bits[b+18] if b+18<32 else 0) for b in range(32)]
masks=np.stack([np.frombuffer(v.to_bytes(624*4,"little"),dtype="<u4").copy() for v in bits[:24]])
del state,bits
def seedstate(seed):
    out=np.empty(624,dtype=np.uint32);v=seed;out[0]=v
    for i in range(1,624):
        v=(1812433253*(v^(v>>30))+i)&0xffffffff;out[i]=v
    return out
for seed in [0,1,42,529,123456789]:
    st=seedstate(seed)
    calc=sum((int(np.bitwise_xor.reduce(st&masks[b])).bit_count()&1)<<b for b in range(24))
    truth=int(np.random.RandomState(seed).randint(0,2**32,size=pos+1,dtype=np.uint32)[pos])&0xffffff
    print("GF2 verification",seed,calc,truth,calc==truth)
    assert calc==truth
np.savez("/work/mt_jump_masks.npz",masks=masks,pos=np.array(pos))
print("mask calculation seconds",time.time()-start,"compiler",shutil.which("gcc"))
source=r'''
#include <stdint.h>
#include <stddef.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif
uint64_t search(uint64_t lo,uint64_t hi,const uint32_t *m8,const uint32_t *m16,
                uint32_t target,uint32_t *hits,uint64_t cap) {
    uint64_t count=0;
    uint32_t st[624];
    for(uint64_t seed=lo;seed<hi;seed++) {
        uint32_t s=(uint32_t)seed;
#ifdef __AVX2__
        __m256i acc=_mm256_setzero_si256();
        for(unsigned i=0;i<624;i++){
            if(i) s=1812433253U*(s^(s>>30))+i;
            st[i]=s;
            __m256i mm=_mm256_loadu_si256((const __m256i *)(m8+8*i));
            acc=_mm256_xor_si256(acc,_mm256_and_si256(mm,_mm256_set1_epi32(s)));
        }
        uint32_t aa[8];_mm256_storeu_si256((__m256i *)aa,acc);
#else
        uint32_t aa[8]={0};
        for(unsigned i=0;i<624;i++){
            if(i) s=1812433253U*(s^(s>>30))+i;
            st[i]=s;
            for(unsigned k=0;k<8;k++)aa[k]^=(s&m8[8*i+k]);
        }
#endif
        unsigned low=0;
        for(unsigned k=0;k<8;k++)low|=((unsigned)__builtin_parity(aa[k]))<<k;
        if(low!=(target&255U))continue;
        uint32_t bb[16]={0};
        for(unsigned i=0;i<624;i++)
            for(unsigned k=0;k<16;k++)bb[k]^=(st[i]&m16[16*i+k]);
        unsigned rest=0;
        for(unsigned k=0;k<16;k++)rest|=((unsigned)__builtin_parity(bb[k]))<<k;
        if(rest!=(target>>8))continue;
        if(count<cap)hits[count]=(uint32_t)seed;
        count++;
    }
    return count;
}
'''
Path("/work/seedfilter.c").write_text(source)
if shutil.which("gcc"):
    p=subprocess.run(["gcc","-O3","-march=native","-shared","-fPIC","-std=c11",
                      "/work/seedfilter.c","-o","/work/seedfilter.so"],capture_output=True,text=True)
    print("compiler status",p.returncode,p.stderr[:1000]);p.check_returncode()
    lib=ctypes.CDLL("/work/seedfilter.so")
    ptr=ctypes.POINTER(ctypes.c_uint32)
    lib.search.argtypes=[ctypes.c_uint64,ctypes.c_uint64,ptr,ptr,ctypes.c_uint32,ptr,ctypes.c_uint64]
    lib.search.restype=ctypes.c_uint64
    m8=np.ascontiguousarray(masks[:8].T);m16=np.ascontiguousarray(masks[8:].T)
    toy=int(np.random.RandomState(42).randint(0,2**32,size=pos+1,dtype=np.uint32)[pos])&0xffffff
    def run(rng):
        out=np.empty(100,dtype=np.uint32)
        n=lib.search(*rng,m8.ctypes.data_as(ptr),m16.ctypes.data_as(ptr),toy,out.ctypes.data_as(ptr),100)
        return out[:min(int(n),100)].copy()
    ts=time.time()
    with ThreadPoolExecutor(max_workers=2) as pool:
        hits=list(pool.map(run,[(0,500000),(500000,1000000)]))
    print("benchmark million seeds seconds",time.time()-ts,"hits",hits)
    assert any(42 in x for x in hits)
