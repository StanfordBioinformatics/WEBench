# WHY: Audit the existing candidate against EXECUTE results and prepare fixed, unfitted synthetic diagnostics.
import numpy as np, hashlib
from scipy.ndimage import gaussian_filter
S=np.load("/work/pass_1.npz")
C=np.load("/work/pass_2.npz")
M=np.load("/work/answer_design.npz")
for j,p in enumerate(["A","B"]):
    src=S[p+"__outputs"].astype(float)
    dst=C["answer__outputs"][:,8*j:8*j+8].astype(float)
    err=(dst-dst.mean(1,keepdims=True))-(src-src.mean(1,keepdims=True))
    print(p,"centered logit max error",np.abs(err).max(),"RMS",np.sqrt(np.mean(err**2)),
          "argmax agreement",int((src.argmax(1)==dst.argmax(1)).sum()),"/",len(src))
    keep=M[p+"_conv6"]; dropped=np.setdiff1d(np.arange(128),keep)
    print("dropped conv6 pooled max",S[p+"__pooled"][:,dropped].max())
    print("folded fc1 minimum returned activation",S[p+"__fc1"][:,M[p+"_fc1_linear"]].min())
    print("dropped fc1 maximum returned activation",S[p+"__fc1"][:,M[p+"_fc1_dropped"]].max())
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/candidate_sha256.txt","w").write(digest)
print("candidate SHA256",digest)

rng=np.random.default_rng(620315)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images=[]
for i in range(32):
    x=np.zeros((3,64,64),float)
    # Multiscale textures with varied color correlation, contrast, and brightness.
    for sigma,amp in [(0,.08),(1,.15),(3,.25),(8,.4),(16,.4)]:
        noise=rng.normal(size=(3,64,64))
        if sigma:
            noise=gaussian_filter(noise,sigma=(0,sigma,sigma))
        noise/=max(noise.std(),1e-12)
        x+=amp*noise
    if i%3==0:
        x=.8*x.mean(0,keepdims=True)+.2*x
    theta=rng.uniform(0,2*np.pi)
    gradient=np.cos(theta)*xx+np.sin(theta)*yy
    x+=rng.uniform(-.8,.8,(3,1,1))*gradient
    if i%4 in [1,2]:
        for _ in range(3):
            cx,cy=rng.uniform(-.7,.7,2)
            sx,sy=rng.uniform(.15,.8,2)
            blob=np.exp(-((xx-cx)**2/sx**2+(yy-cy)**2/sy**2)*2)
            x+=rng.uniform(-1.2,1.2,(3,1,1))*blob
    if i%4==3:
        stripes=np.sin(rng.uniform(4,25)*gradient)
        x+=rng.uniform(-.7,.7,(3,1,1))*stripes
    x=x*rng.uniform(.35,1.4)+rng.uniform(-1.2,1.2,(3,1,1))
    images.append(np.clip(x,-2,2))
images=np.asarray(images,dtype=np.float32)
np.save("/work/diagnostics.npy",images)
for j in range(8):
    np.save(f"/work/diagnostics_{j}.npy",images[4*j:4*j+4])
print("saved",images.shape,"fixed synthetic images")
