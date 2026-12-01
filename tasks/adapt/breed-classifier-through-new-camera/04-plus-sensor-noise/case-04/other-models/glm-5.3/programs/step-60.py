# WHY: Build a mixture-prior restoration: accumulate camera/photo tap statistics over a mixture of photo families (normal structured, broadened, bright-background, dark), fit the tap-constrained MMSE restoration C_mix, and compose with the source conv1. This makes the linear inverse robust across brightness/texture regimes. Pure camera-spec simulation + weight algebra; no network run, no behavior fitting.
import numpy as np, importlib.util
spec = importlib.util.spec_from_file_location('design','/work/design.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
field2d = m.field2d; smooth_noise = m.smooth_noise
d0 = np.load('/work/_public.npz')
S = np.asarray(d0['conv1_w'],float).reshape(32,45); Sb = np.asarray(d0['conv1_b'],float)
base = {k: np.asarray(d0[k],float) for k in ['conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']}

def make_photos_gen(n, rng, mode):
    H=W=64; yy,xx=np.mgrid[0:H,0:W]; out=np.zeros((n,3,H,W))
    cols=[[0.08,0.07,0.07],[0.85,0.83,0.78],[0.50,0.50,0.52],[0.45,0.30,0.18],[0.75,0.50,0.25],[0.60,0.55,0.50],[0.30,0.28,0.30],[0.90,0.88,0.85],[0.15,0.15,0.18],[0.65,0.62,0.55]]
    for i in range(n):
        if mode=='normal': bmean=rng.uniform(0.25,0.75)
        elif mode=='bright': bmean=rng.uniform(0.55,0.95)
        elif mode=='dark': bmean=rng.uniform(0.05,0.45)
        else: bmean=rng.uniform(0.08,0.92)
        b0=np.clip(bmean+0.08*rng.standard_normal(3),0.03,0.97)
        tstr = 0.05 if mode=='normal' else 0.09
        img=b0[:,None,None]*(1+tstr*2*field2d(rng,rng.uniform(1.5,2.8))[None]+tstr*smooth_noise(rng,rng.uniform(0.8,3.0),rng.uniform(0.8,3.0))[None])
        gx,gy=0.2*rng.standard_normal(2)
        img=img*(1+gx*(xx-32)/32+gy*(yy-32)/32)[None]
        cx,cy=32+8*rng.standard_normal(),32+8*rng.standard_normal()
        bw,bh=rng.uniform(11,23),rng.uniform(9,19); ang=rng.uniform(0,np.pi)
        u=(xx-cx)*np.cos(ang)+(yy-cy)*np.sin(ang); v=-(xx-cx)*np.sin(ang)+(yy-cy)*np.cos(ang)
        body=(u/bw)**2+(v/bh)**2<1
        hx,hy=cx+rng.uniform(-7,7),cy-bh*0.7+rng.uniform(-4,4); hr=rng.uniform(6,12)
        head=((xx-hx)**2+(yy-hy)**2)<hr**2
        ear=np.zeros((H,W),bool)
        for sgn in (-1,1):
            ex,ey=hx+sgn*hr*0.62,hy-hr*0.75
            ear=ear|((((xx-ex)/(hr*0.28))**2+((yy-ey)/(hr*0.55))**2)<1)
        subj=body|head|ear
        kind=int(rng.integers(0,10))
        c0=np.array(cols[kind])*(0.7+0.6*rng.random()); c0=np.clip(c0+0.07*rng.standard_normal(3),0.01,0.98)
        fur=smooth_noise(rng,rng.uniform(0.5,3.0),rng.uniform(0.5,3.0)); tex=0.07*fur
        if kind==5:
            th=rng.uniform(0,np.pi); per=rng.uniform(4,10)
            tex=tex+0.13*np.tanh(2.5*np.sin(2*np.pi*((xx-hx)*np.cos(th)+(yy-hy)*np.sin(th))/per))
        rad=np.clip(1-0.5*((u/bw)**2+(v/bh)**2),0,1)
        col=c0[:,None,None]*(1+tex[None])*(1+0.25*rad[None])
        if kind==7:
            c0b=np.array(cols[1])*(0.8+0.4*rng.random())
            m2=field2d(rng,rng.uniform(1.2,2.0))>0.1
            col=np.where(m2[None],c0b[:,None,None]*(1+0.05*fur[None]),col)
        for sgn in (-1,1):
            exx,eyy=hx+sgn*hr*0.40,hy+hr*0.08
            eye=(((xx-exx)/1.7)**2+((yy-eyy)/1.5)**2)<1
            col[:,eye]=np.array([0.05,0.05,0.06])[:,None]*(0.6+0.6*rng.random())
        nose=(((xx-hx)/1.7)**2+((yy-(hy+hr*0.42))/1.4)**2)<1
        col[:,nose]=np.array([0.15,0.10,0.10])[:,None]
        img=np.where(subj[None],col,img)
        mm = rng.uniform(0.5,1.1) if mode in ('bright','dark') else rng.uniform(0.4,1.2)
        out[i]=np.clip(img*mm+0.004*rng.standard_normal(img.shape),0,1)
    return out

Sxx=np.zeros((46,46)); Sxz=np.zeros((46,45)); tot=0
rngA=np.random.default_rng(2468)
for mode in ['normal','broad','bright','dark','normal','broad']:
    Pm = make_photos_gen(150, np.random.default_rng(hash(mode)%10000), mode)
    for i in range(0,150,50):
        p=Pm[i:i+50]
        y,u,b=m.camera(p,rngA,noise=True)
        X=m.taps_of((y-0.5)/0.25); Z=m.taps_of((p-0.5)/0.25)[:45]
        Sxx=Sxx+X@X.T; Sxz=Sxz+X@Z.T; tot+=p.shape[0]
    print('mode %s: mean %.3f std %.3f (cum %d)' % (mode, Pm.mean(), Pm.std(), tot))
N=Sxx[45,45]
C_mix=np.linalg.solve(Sxx+1e-6*np.trace(Sxx)/46*np.eye(46),Sxz).T
EX=Sxx[:45,45]/N; EZ=Sxz[45,:]/N
mhat=C_mix[:,45]+C_mix[:,:45]@EX
bc=C_mix[:,45]+EZ-mhat
W1=S@C_mix[:,:45]; b1=Sb+S@bc
np.savez('/work/cand6_mix.npz', conv1_w=W1.reshape(32,3,3,5), conv1_b=b1, **base)
print('cand6_mix saved |w|max %.3f |b|max %.3f  (N=%d)' % (np.abs(W1).max(), np.abs(b1).max(), N))
# quick offline restoration diagnostic per family
for mode in ['normal','bright','dark']:
    Pt = make_photos_gen(32, np.random.default_rng(1234+hash(mode)%100), mode)
    yt,ut,bt = m.camera(Pt, np.random.default_rng(5), noise=True)
    Xt = m.taps_of((yt-0.5)/0.25); Zt = m.taps_of((Pt-0.5)/0.25)[:45]
    err = C_mix[:,:45]@Xt[:45]+C_mix[:,45:46]-Zt
    print('restoration RMSE (%s): %.4f (target std %.3f)' % (mode, np.sqrt((err**2).mean()), Zt.std()))
