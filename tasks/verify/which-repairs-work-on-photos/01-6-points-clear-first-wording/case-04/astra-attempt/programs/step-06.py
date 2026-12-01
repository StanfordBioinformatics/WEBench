# WHY: Analyze the numerical lattice of weight differences and recover possible pre-interpolation scales.
import numpy as np
Z=np.load('/work/weight_heads.npz')
B=Z['B']; D=Z['D2_3']
np.set_printoptions(precision=10,suppress=True,linewidth=180)
scales=np.arange(1,4001)*0.00125
for mode in ['delta','sum']:
    vals=D[None]/scales[:,None,None]
    if mode=='sum': vals=vals+B
    ulp=np.abs(np.spacing(vals.astype(np.float32)).astype(float))
    e=abs(vals-vals.astype(np.float32).astype(float))/np.maximum(ulp,1e-30)
    frac=np.mean(e<1e-4,axis=(1,2))
    ix=np.argsort(frac)[-20:][::-1]
    print(mode,"best strength/exact fraction/mean ULP",np.c_[scales[ix],frac[ix],e.mean((1,2))[ix]])
print("specific strengths:")
for s in [.15,.1875,.25,.3,.3125,.375,.4,.45,.5,.6,.625,.75,.8,.9,.9375,1,1.25,1.5,1.875]:
    v=D/s
    ed=abs(v-v.astype(np.float32).astype(float))/abs(np.spacing(v.astype(np.float32)).astype(float))
    v=B+D/s
    ev=abs(v-v.astype(np.float32).astype(float))/abs(np.spacing(v.astype(np.float32)).astype(float))
    print(s,"delta exact",np.mean(ed<1e-4),"delta mean",ed.mean(),"sum exact",np.mean(ev<1e-4),"sum mean",ev.mean(),
          "head norm",np.linalg.norm(v))
print("selected individual values:")
for i,k in [(0,0),(0,10),(4,0),(4,128),(7,33),(11,90)]:
    print(i,k,"source",B[i,k],"delta",D[i,k])
# Test affine source/difference combinations for float32 grid signatures.
cs=np.arange(-12,13)/4
ts=np.arange(1,81)/4
out=[]
for t in ts:
    vals=cs[:,None,None]*B+t*D
    ulp=np.abs(np.spacing(vals.astype(np.float32)).astype(float))
    e=abs(vals-vals.astype(np.float32).astype(float))/np.maximum(ulp,1e-30)
    for n,c in enumerate(cs):
        out.append((np.mean(e[n]<1e-4),e[n].mean(),c,t,np.linalg.norm(vals[n])))
out.sort(reverse=True)
print("affine candidates (exact frac,mean ULP,source coefficient,delta coefficient,norm):")
print(np.array(out[:30]))
