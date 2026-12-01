# WHY: Generate additional numeric inputs independently of all network results,
# and verify mean-cancellation coefficients directly from the final weights.
import numpy as np
rng=np.random.default_rng(840217)
y,x=np.mgrid[0:32,0:32]
x=(x+.5)/32;y=(y+.5)/32
images=[]
for i in range(16):
    lum=np.zeros((32,32))
    for k in range(1,9):
        fx=int(rng.integers(0,7));fy=int(rng.integers(0,7))
        if fx==fy==0:fx=1
        lum+=np.sin(2*np.pi*(fx*x+fy*y)+rng.uniform(-np.pi,np.pi))/(1+fx*fx+fy*fy)**.65
    lum/=max(np.std(lum),1e-12)
    rgb=np.repeat(lum[None],3,axis=0)
    for c in range(3):
        rgb[c]+=.3*np.sin(2*np.pi*(rng.integers(1,4)*x+rng.integers(0,4)*y)+rng.uniform(-np.pi,np.pi))
    mean=[-.45,-.15,.15,.45][i//4]
    contrast=[.15,.25,.4,.55][i%4]
    rgb=mean+contrast*rgb
    rgb+=rng.uniform(-.13,.13,(3,1,1))
    images.append(np.clip(rgb,-1,1))
images=np.array(images,dtype=np.float64)
np.save("/work/probes_fields_a.npy",images[:8])
np.save("/work/probes_fields_b.npy",images[8:])
print("generated fields",images.shape,"range",images.min(),images.max())

T=np.load("/work/answer.npz")
head_delta=T["w10"][:,1]-T["w10"][:,0]
cancel=np.einsum("o,oiyx->iyx",head_delta,T["w9"])
e8=float(np.load("/work/final_head_analysis.npz")["e8"])
print("normalized feature-kernel mean-cancellation residual",
      np.max(abs(cancel[:12]))*e8)
