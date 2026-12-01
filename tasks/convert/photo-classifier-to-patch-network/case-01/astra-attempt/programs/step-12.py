# WHY: Generate bounded synthetic inputs for EXECUTE-only sanity tests and record the frozen submission hash.
import numpy as np, hashlib
s=np.load("/work/scale_factors.npz");f=np.load("/work/algebraic_factors.npz")
rng=np.random.default_rng(202607)
n=64;fr=np.fft.fftfreq(n);rad=fr[:,None]**2+fr[None,:]**2
modes=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
modes/=np.linalg.norm(modes,axis=1)[:,None]
lengths=[0,.6,1.2,2.5,5.,10.,32.,1e6]
coef=s["cov_coeff"].reshape(3,8)
images=[]
for j in range(8):
    img=np.broadcast_to(f["rgb_center"][:,None,None],(3,n,n)).copy()
    for k,mode in enumerate(modes):
        field=np.zeros((n,n))
        for a,ell in zip(coef[k],lengths):
            spec=np.exp(-2*np.pi**2*ell*ell*rad)
            spec*=n*n/spec.sum()
            noise=rng.standard_normal((n,n))
            field+=np.sqrt(a)*np.fft.ifft2(np.fft.fft2(noise)*np.sqrt(spec)).real
        img+=mode[:,None,None]*field
    images.append(np.clip(img,-2,2))
yy,xx=np.mgrid[0:n,0:n]
for j in range(8):
    angle=j*np.pi/8
    coord=np.cos(angle)*(xx-31.5)+np.sin(angle)*(yy-31.5)
    texture=.45*np.sin(coord*2*np.pi/(3+2*j))
    mask=np.exp(-((xx-31.5)**2/(180+12*j)+(yy-31.5)**2/(330-15*j)))
    color=np.array([np.cos(j),np.sin(j),np.cos(.7*j)])*.35
    img=f["rgb_center"][:,None,None]+(.8*mask-.4+texture)[None,:,:]
    img=img+color[:,None,None]*mask[None,:,:]
    images.append(np.clip(img,-2,2))
arr=np.asarray(images,dtype=np.float32)
np.save("/work/sanity_inputs.npy",arr)
np.save("/work/sanity_a.npy",arr[:8])
np.save("/work/sanity_b.npy",arr[8:])
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/frozen_submission.sha256","w").write(digest+"\n")
print("frozen SHA256",digest)
print("synthetic input shape",arr.shape,"range",float(arr.min()),float(arr.max()))
