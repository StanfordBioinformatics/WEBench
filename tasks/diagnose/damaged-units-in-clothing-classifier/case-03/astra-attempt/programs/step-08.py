# WHY: Build and validate a fast MT19937 seed-fingerprint search, using only differences between supplied weights.
import numpy as np, subprocess, time
from pathlib import Path
s=np.load("/work/source.npz")
target=float(s["W1"][0,0]-s["W1"][0,1])
code=r'''
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
static inline __m256i step(__m256i x,int i) {
    return _mm256_add_epi32(_mm256_mullo_epi32(_mm256_xor_si256(x,_mm256_srli_epi32(x,30)),_mm256_set1_epi32(1812433253U)),_mm256_set1_epi32(i));
}
static inline __m256i output(__m256i a,__m256i b,__m256i c) {
    __m256i y=_mm256_or_si256(_mm256_and_si256(a,_mm256_set1_epi32(0x80000000U)),_mm256_and_si256(b,_mm256_set1_epi32(0x7fffffff)));
    __m256i z=_mm256_xor_si256(c,_mm256_srli_epi32(y,1));
    z=_mm256_xor_si256(z,_mm256_and_si256(_mm256_sub_epi32(_mm256_setzero_si256(),_mm256_and_si256(b,_mm256_set1_epi32(1))),_mm256_set1_epi32(0x9908b0dfU)));
    z=_mm256_xor_si256(z,_mm256_srli_epi32(z,11));
    z=_mm256_xor_si256(z,_mm256_and_si256(_mm256_slli_epi32(z,7),_mm256_set1_epi32(0x9d2c5680U)));
    z=_mm256_xor_si256(z,_mm256_and_si256(_mm256_slli_epi32(z,15),_mm256_set1_epi32(0xefc60000U)));
    return _mm256_and_si256(_mm256_xor_si256(z,_mm256_srli_epi32(z,18)),_mm256_set1_epi32(0xffffff));
}
int main(int argc,char**argv) {
    uint64_t lo=strtoull(argv[1],0,10),hi=strtoull(argv[2],0,10);
    double target=atof(argv[3]),tol=atof(argv[4]);
    FILE *f=fopen(argv[5],"wb");
    int L=(int)floor((target-tol)*(28.0*8388608.0));
    int H=(int)ceil((target+tol)*(28.0*8388608.0));
    long long count=0;
    #pragma omp parallel for schedule(static) reduction(+:count)
    for(uint64_t k=lo;k<hi;k+=32) {
        __m256i a[4],b[4],c[4],x[4],d[4],o[4];
        for(int z=0;z<4;z++) {
            uint32_t q=(uint32_t)(k+8*z);
            a[z]=_mm256_setr_epi32(q,q+1,q+2,q+3,q+4,q+5,q+6,q+7);
            b[z]=step(a[z],1);c[z]=step(b[z],2);x[z]=c[z];
        }
        for(int i=3;i<=397;i++) for(int z=0;z<4;z++) x[z]=step(x[z],i);
        for(int z=0;z<4;z++) {
            o[z]=output(a[z],b[z],x[z]); x[z]=step(x[z],398);
            d[z]=_mm256_sub_epi32(o[z],output(b[z],c[z],x[z]));
            __m256i mask=_mm256_and_si256(_mm256_cmpgt_epi32(d[z],_mm256_set1_epi32(L-1)),_mm256_cmpgt_epi32(_mm256_set1_epi32(H+1),d[z]));
            int bits=_mm256_movemask_ps(_mm256_castsi256_ps(mask));
            if(bits) for(int lane=0;lane<8;lane++) if(bits&(1<<lane)) {
                uint32_t seed=(uint32_t)(k+8*z+lane);
                #pragma omp critical
                fwrite(&seed,4,1,f);
                count++;
            }
        }
    }
    fclose(f);printf("matches %lld\n",count); return 0;
}
'''
Path("/work/seedsearch.c").write_text(code)
r=subprocess.run(["gcc","-O3","-mavx2","-fopenmp","/work/seedsearch.c","-lm","-o","/work/seedsearch"],capture_output=True,text=True)
print("compiler",r.returncode,r.stderr)
if r.returncode==0:
    t=time.time()
    r=subprocess.run(["/work/seedsearch","0","1000000",str(target),"0.000003","/work/seeds_1m.bin"],capture_output=True,text=True,env={"OMP_NUM_THREADS":"2"})
    print("benchmark seconds",time.time()-t,r.stdout,r.stderr)
    seeds=np.fromfile("/work/seeds_1m.bin",np.uint32)
    print("candidates",seeds[:30],"total",len(seeds))
    print("max validation error",max([abs((((np.random.RandomState(int(seed)).randint(0,2**32,size=2,dtype=np.uint32)&0xffffff).astype(float)[0]-
        (np.random.RandomState(int(seed)).randint(0,2**32,size=2,dtype=np.uint32)&0xffffff).astype(float)[1])/(28*8388608))-target) for seed in seeds],default=0))
