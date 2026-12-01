# WHY: Build and benchmark a vectorized MT19937 fingerprint search; this only compares initialization formulas with weights.
import numpy as np, subprocess, ctypes, time, shutil
from pathlib import Path
print("compiler",shutil.which("g++"))
code=r'''
#include <cstdint>
#include <cmath>
#include <atomic>
#include <algorithm>
#include <omp.h>
static inline uint32_t temp(uint32_t x){
 x^=x>>11; x^=(x<<7)&0x9d2c5680U; x^=(x<<15)&0xefc60000U; x^=x>>18;
 return x&0xffffffU;
}
extern "C" long search(uint64_t begin,uint64_t end,const double* obs,double tol,
                        uint64_t* seeds,int* rows,long cap){
 const int N=256; std::atomic<long> count(0);
 #pragma omp parallel for num_threads(2) schedule(static)
 for(uint64_t base=begin;base<end;base+=N){
  alignas(64) uint32_t m[N],a[N],b[N],c[N],v0[N],v1[N],v2[N];
  int n=std::min<uint64_t>(N,end-base);
  for(int k=0;k<n;k++)m[k]=uint32_t(base+k);
  for(uint32_t i=1;i<=399;i++){
   #pragma omp simd
   for(int k=0;k<n;k++)m[k]=1812433253U*(m[k]^(m[k]>>30))+i;
   if(i==1)std::copy(m,m+n,a);
   if(i==2)std::copy(m,m+n,b);
   if(i==3)std::copy(m,m+n,c);
   if(i==397)std::copy(m,m+n,v0);
   if(i==398)std::copy(m,m+n,v1);
   if(i==399)std::copy(m,m+n,v2);
  }
  for(int k=0;k<n;k++){
   uint32_t y0=(uint32_t(base+k)&0x80000000U)|(a[k]&0x7fffffffU);
   uint32_t y1=(a[k]&0x80000000U)|(b[k]&0x7fffffffU);
   uint32_t y2=(b[k]&0x80000000U)|(c[k]&0x7fffffffU);
   int64_t u0=temp(v0[k]^(y0>>1)^((y0&1)?0x9908b0dfU:0));
   int64_t u1=temp(v1[k]^(y1>>1)^((y1&1)?0x9908b0dfU:0));
   int64_t u2=temp(v2[k]^(y2>>1)^((y2&1)?0x9908b0dfU:0));
   double d1=u1-u0,d2=u2-u0;
   for(int j=0;j<12;j++)if(std::abs(d1-obs[2*j])<tol && std::abs(d2-obs[2*j+1])<tol){
    long q=count.fetch_add(1);
    if(q<cap){seeds[q]=base+k;rows[q]=j;}
   }
  }
 }
 return count.load();
}
'''
Path("/work/fingerprint.cpp").write_text(code)
p=subprocess.run(["g++","-O3","-march=native","-fopenmp","-shared","-fPIC","/work/fingerprint.cpp","-o","/work/fingerprint.so"],capture_output=True,text=True)
print("compile",p.returncode,p.stderr)
if p.returncode==0:
    lib=ctypes.CDLL("/work/fingerprint.so")
    f=lib.search
    f.argtypes=[ctypes.c_uint64,ctypes.c_uint64,np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS"),ctypes.c_double,np.ctypeslib.ndpointer(np.uint64),np.ctypeslib.ndpointer(np.int32),ctypes.c_long]
    f.restype=ctypes.c_long
    A=np.load("/work/source_weights.npz")["W1"]
    obs=np.ascontiguousarray((A[:,1:3]-A[:,0,None])*14*2**24)
    ss=np.empty(20000,dtype=np.uint64); jj=np.empty(20000,dtype=np.int32)
    t=time.time();n=f(0,2000000,obs,1e-5*14*2**24,ss,jj,len(ss))
    print("benchmark seconds",time.time()-t,"hits",n)
    print(list(zip(ss[:min(n,100)],jj[:min(n,100)])))
    np.savez("/work/fast_seed_benchmark.npz",seeds=ss[:n],rows=jj[:n])
