# WHY: Generate a diverse 48-image evaluation set spanning the photo families (normal with subject-size variation, broadened, breed-signature), with fresh camera noise. Also build the pre-declared tau-scaled variant of cand8_avg (xhat_tau = mu + tau*(xhat - mu), compensating the MMSE shrinkage in the conv1 row-space; tau=1.15) by pure weight algebra. No network run.
import numpy as np, importlib.util
spec = importlib.util.spec_from_file_location('design','/work/design.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d0 = np.load('/work/_public.npz')
S = np.asarray(d0['conv1_w'],float).reshape(32,45); Sb = np.asarray(d0['conv1_b'],float)
base = {k: np.asarray(d0[k],float) for k in ['conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']}

# --- tau variant of cand8_avg ---
C = np.load('/work/C_avg.npy')   # [45,46]
st = np.load('/work/design_state.npz')
Sxx = st['Sxx']; Sxz = st['Sxz']
N = Sxx[45,45]; EX = Sxx[:45,45]/N; EZ = Sxz[45,:]/N
mhat = C[:,45] + C[:,:45]@EX
bc = C[:,45] + EZ - mhat           # xhat = C[:,:45] x + bc has mean EZ
Wc = C[:,:45]
for tau, nm in [(1.0,'cand8_avg'), (1.15,'cand9_tau115')]:
    W1 = tau*S@Wc
    b1 = Sb + tau*S@bc + (1-tau)*S@EZ
    np.savez('/work/%s.npz'%nm, conv1_w=W1.reshape(32,3,3,5), conv1_b=b1, **base)
    print('%s saved |w|max %.3f |b|max %.3f' % (nm, np.abs(W1).max(), np.abs(b1).max()))

# --- diverse 48-image eval set ---
import io, contextlib
# reuse generators by re-executing their definitions from saved code? Simpler: rebuild here compactly.
def field2d(rng,alpha,s=64):
    f=np.fft.fftfreq(s); F=(f[:,None]**2+f[None,:]**2+1e-12)**(-alpha/2); F[0,0]=0
    z=F*(rng.standard_normal((s,s))+1j*rng.standard_normal((s,s)))
    x=np.real(np.fft.ifft2(z)); return x/(x.std()+1e-9)
def smooth_noise(rng,sx,sy,s=64):
    f=np.fft.fftfreq(s); Z=rng.standard_normal((s,s)); Fz=np.fft.fft2(Z)
    Hm=np.exp(-2*np.pi**2*sx**2*f[:,None]**2)*np.exp(-2*np.pi**2*sy**2*f[None,:]**2)
    x=np.real(np.fft.ifft2(Fz*Hm)); return x/(x.std()+1e-9)
def gen_photo(rng, family):
    H=W=64; yy,xx=np.mgrid[0:H,0:W]
    cx,cy=32+7*rng.standard_normal(),32+7*rng.standard_normal()
    if family=='closeup': bw,bh=rng.uniform(20,30),rng.uniform(16,26)
    else: bw,bh=rng.uniform(11,22),rng.uniform(9,18)
    ang=rng.uniform(0,np.pi)
    u=(xx-cx)*np.cos(ang)+(yy-cy)*np.sin(ang); v=-(xx-cx)*np.sin(ang)+(yy-cy)*np.cos(ang)
    body=(u/bw)**2+(v/bh)**2<1
    hx,hy=cx+rng.uniform(-6,6),cy-bh*0.7+rng.uniform(-3,3); hr=rng.uniform(7,11)
    head=((xx-hx)**2+(yy-hy)**2)<hr**2
    ear=np.zeros((H,W),bool); erect=rng.random()<0.5
    for sgn in (-1,1):
        ex,ey=hx+sgn*hr*0.62,hy-hr*(0.75 if erect else 0.35)
        ear=ear|((((xx-ex)/(hr*0.26 if erect else hr*0.5))**2+((yy-ey)/(hr*0.6 if erect else hr*0.28))**2)<1)
    subj=body|head|ear
    bmean={'normal':rng.uniform(0.2,0.8),'broad':rng.uniform(0.08,0.92),'breed':rng.uniform(0.15,0.8),'closeup':rng.uniform(0.2,0.8)}[family]
    bg=np.clip(bmean+0.06*rng.standard_normal(3),0.03,0.95)
    img=bg[:,None,None]*(1+0.09*field2d(rng,2.2)[None]+0.06*smooth_noise(rng,1.5,1.5)[None])
    gx,gy=0.18*rng.standard_normal(2)
    img=img*(1+gx*(xx-32)/32+gy*(yy-32)/32)[None]
    fur=smooth_noise(rng,rng.uniform(0.7,2.5),rng.uniform(0.7,2.5))
    cols=[[0.08,0.07,0.07],[0.85,0.83,0.78],[0.50,0.50,0.52],[0.45,0.30,0.18],[0.75,0.50,0.25],[0.60,0.55,0.50],[0.30,0.28,0.30],[0.90,0.88,0.85],[0.55,0.38,0.25],[0.45,0.5,0.58],[0.88,0.85,0.78],[0.72,0.56,0.40],[0.28,0.22,0.20]]
    c0=np.clip(np.array(cols[int(rng.integers(0,13))])*(0.8+0.4*rng.random())+0.06*rng.standard_normal(3),0.01,0.98)
    col=c0[:,None,None]*(1+0.10*fur[None])
    if rng.random()<0.25:
        pa=field2d(rng,1.5)>0.3
        cp=np.clip(np.array(cols[int(rng.integers(0,13))])*(0.8+0.4*rng.random())+0.05*rng.standard_normal(3),0.01,0.98)
        col[:,pa]=cp[:,None]*(1+0.10*fur[pa])
    rad=np.clip(1-0.4*((u/bw)**2+(v/bh)**2),0,1)
    col=col*(1+0.18*rad[None])
    for sgn in (-1,1):
        exx,eyy=hx+sgn*hr*0.38,hy+hr*0.08
        eye=(((xx-exx)/1.7)**2+((yy-eyy)/1.5)**2)<1
        col[:,eye]=np.array([0.06,0.06,0.07])[:,None]*(0.7+0.5*rng.random())
    nose=(((xx-hx)/1.6)**2+((yy-(hy+hr*0.42))/1.3)**2)<1
    col[:,nose]=np.array([0.16,0.11,0.11])[:,None]
    img=np.where(subj[None],col,img)
    return np.clip(img*rng.uniform(0.45,1.15)+0.004*rng.standard_normal(img.shape),0,1)

rngE=np.random.default_rng(20240707)
fams=(['normal']*14+['broad']*10+['breed']*14+['closeup']*10)
E=np.zeros((48,3,64,64))
for i,fm in enumerate(fams):
    E[i]=gen_photo(rngE,fm)
print('eval48 photos: mean %.3f std %.3f'%(E.mean(),E.std()))
ye,ue,be=m.camera(E,np.random.default_rng(20240708),noise=True)
np.save('/work/eval48_photo.npy',((E-0.5)/0.25).reshape(48,-1))
np.save('/work/eval48_cam.npy',((ye-0.5)/0.25).reshape(48,-1))
np.save('/work/eval48_photo_p1.npy',((E[:16]-0.5)/0.25).reshape(16,-1))
np.save('/work/eval48_photo_p2.npy',((E[16:32]-0.5)/0.25).reshape(16,-1))
np.save('/work/eval48_photo_p3.npy',((E[32:]-0.5)/0.25).reshape(16,-1))
np.save('/work/eval48_cam_p1.npy',((ye[:16]-0.5)/0.25).reshape(16,-1))
np.save('/work/eval48_cam_p2.npy',((ye[16:32]-0.5)/0.25).reshape(16,-1))
np.save('/work/eval48_cam_p3.npy',((ye[32:]-0.5)/0.25).reshape(16,-1))
print('eval48 saved (families: %s)' % {f:fams.count(f) for f in set(fams)})
