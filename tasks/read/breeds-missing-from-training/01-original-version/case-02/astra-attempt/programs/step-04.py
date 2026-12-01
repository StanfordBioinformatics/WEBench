# WHY: Search a wider seed range using correlations between weights and initialization templates.
# This native arithmetic helper does not implement or run the neural network.
import numpy as np, subprocess, shutil, time
from pathlib import Path
cc=shutil.which("gcc")
if cc is None:
    print("No compiler available; wider search skipped.")
else:
    w=np.asarray(W["conv1_w"])[0].copy()
    w-=w.mean(axis=(1,2),keepdims=True)
    w/=np.linalg.norm(w)
    vals=",".join(f"{float(x):.10g}f" for x in w.ravel())
    src=r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
static const float target[45]={TARGET};
int main(int argc,char**argv) {
 uint64_t lo=strtoull(argv[1],0,10), hi=strtoull(argv[2],0,10);
 const int B=64;
 #pragma omp parallel num_threads(2)
 {
 uint32_t st[570][64];
 float dot[64],ss[64], sm[64], corr[64];
 #pragma omp for schedule(static)
 for(uint64_t base=lo; base<hi; base+=64) {
   for(int j=0;j<B;j++) st[0][j]=(uint32_t)(base+j);
   for(int i=1;i<570;i++)
     for(int j=0;j<B;j++)
       st[i][j]=1812433253U*(st[i-1][j]^(st[i-1][j]>>30))+i;
   for(int oi=0;oi<2;oi++) {
     int off=oi*128;
     for(int j=0;j<B;j++){dot[j]=0;ss[j]=0;}
     for(int c=0;c<3;c++){
       for(int j=0;j<B;j++)sm[j]=0;
       for(int k=0;k<15;k++){
         int i=off+c*15+k;
         for(int j=0;j<B;j++){
           uint32_t y=(st[i][j]&0x80000000U)|(st[i+1][j]&0x7fffffffU);
           y=st[i+397][j]^(y>>1)^((0U-(y&1U))&0x9908b0dfU);
           y^=y>>11; y^=(y<<7)&0x9d2c5680U;
           y^=(y<<15)&0xefc60000U; y^=y>>18;
           float u=(float)(y&0xffffffU)*(1.0f/16777216.0f)-.5f;
           dot[j]+=target[c*15+k]*u;
           ss[j]+=u*u;sm[j]+=u;
         }
       }
       for(int j=0;j<B;j++)ss[j]-=sm[j]*sm[j]/15.0f;
     }
     for(int j=0;j<B;j++)corr[j]=dot[j]/sqrtf(ss[j]);
     for(int j=0;j<B;j++)if(base+j<hi && corr[j]>.75f){
       #pragma omp critical
       printf("%llu %d %.8f\n",(unsigned long long)(base+j),off,corr[j]);
     }
   }
 }
 }
}
'''.replace("TARGET",vals)
    Path("/work/seed_scan.c").write_text(src)
    p=subprocess.run([cc,"-O3","-ffast-math","-march=native","-fopenmp",
                      "/work/seed_scan.c","-lm","-o","/work/seed_scan"],
                     capture_output=True,text=True)
    if p.returncode:
        print("Compilation failed:",p.stderr[:2000])
    else:
        start=time.time()
        r=subprocess.run(["/work/seed_scan","0","10000000"],capture_output=True,text=True)
        Path("/work/seed_scan_0_10m.txt").write_text(r.stdout)
        print("Seconds:",round(time.time()-start,2))
        print("First-filter candidate matches:\n",r.stdout[:10000])
        full=np.asarray(W["conv1_w"]).copy()
        full-=full.mean(axis=(2,3),keepdims=True)
        for line in r.stdout.splitlines():
            seed,off,_=line.split();seed=int(seed);off=int(off)
            raw=np.random.RandomState(seed).randint(0,2**32,off+1440,dtype=np.uint32)
            u=((raw[off:] & 0xffffff).astype(float)/2**24-.5).reshape(32,3,3,5)
            u-=u.mean(axis=(2,3),keepdims=True)
            cor=(u*full).sum(axis=(1,2,3))/(
                np.linalg.norm(u.reshape(32,-1),axis=1)*np.linalg.norm(full.reshape(32,-1),axis=1))
            print("Full validation",seed,off,"mean",round(float(cor.mean()),4),
                  "first eight",np.round(cor[:8],3))
