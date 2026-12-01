# WHY: Bound finite arithmetic over the full input domain and prepare diagnostic inputs without evaluating any network.
import numpy as np, hashlib
from scipy.ndimage import gaussian_filter
from pathlib import Path
n=dict(np.load("/work/answer.npz"))
upper=np.full(3,100.)
bounds=[]
for j in range(1,5):
    w=n[f"c{j}_w"]; b=n[f"c{j}_b"]
    if j==1:
        absolute=np.einsum("oihw,i->o",np.abs(w),upper)+np.abs(b)
        upper=np.maximum(np.einsum("oihw,i->o",np.abs(w),upper)+b,0)*1.002
    else:
        absolute=np.einsum("oihw,i->o",np.abs(w),upper)+np.abs(b)
        upper=np.maximum(np.einsum("oihw,i->o",np.maximum(w,0),upper)+b,0)*1.002
    bounds.append((f"c{j}",float(absolute.max()),float(upper.max())))
flat=np.repeat(upper,64)
absolute=np.abs(n["f1_w"])@flat+np.abs(n["f1_b"])
upper=np.maximum(np.maximum(n["f1_w"],0)@flat+n["f1_b"],0)*1.002
bounds.append(("f1",float(absolute.max()),float(upper.max())))
absolute=np.abs(n["f2_w"])@upper+np.abs(n["f2_b"])
bounds.append(("f2",float(absolute.max()),float(absolute.max())))
print("Conservative interval/arithmetic bounds:",bounds)
assert max(a for _,a,_ in bounds)<1e30
digest=hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
Path("/work/frozen_answer.sha256").write_text(digest+"\n")
print("Frozen answer SHA256:",digest)
print(Path("/work/submission_choice.txt").read_text())
rng=np.random.default_rng(73195)
yy,xx=np.mgrid[:64,:64]
images=[]
for value in [.15,.5,.85]:
    images.append(np.full((3,64,64),value))
images.append(np.stack([xx/63,yy/63,(xx+yy)/126]))
for j in range(12):
    base=gaussian_filter(rng.normal(size=(64,64)),sigma=2.5)
    base/=max(base.std(),1e-8)
    coarse=gaussian_filter(rng.normal(size=(64,64)),sigma=9)
    coarse/=max(coarse.std(),1e-8)
    center=rng.uniform(25,39,2); radii=rng.uniform(12,24,2)
    ellipse=((yy-center[0])/radii[0])**2+((xx-center[1])/radii[1])**2
    mask=1/(1+np.exp(np.clip(5*(ellipse-1),-30,30)))
    bg=rng.uniform(.22,.68,(3,1,1))
    fg=rng.uniform(.12,.85,(3,1,1))
    texture=.09*base+.06*coarse
    u=bg*(1-mask)+fg*mask+texture[None,:,:]
    u+=rng.normal(0,.015,(3,64,64))
    images.append(np.clip(u,0,1))
x=np.asarray(images,dtype=np.float32)*4-2
u=np.clip(x*.25+.5,0,1)
dark=(u*u-.5)/.25
np.save("/work/diagnostic_inputs.npy",x)
np.save("/work/diagnostic_dark_inputs.npy",dark.astype(np.float32))
print("Prepared synthetic diagnostics:",x.shape,"range",float(x.min()),float(x.max()))
