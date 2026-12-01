# WHY: Build a broadened photo prior (wider brightness/contrast/texture ranges) and refit the tap-constrained MMSE restoration C_ls_broad from it (target = photo taps, regressor = camera taps through the exact camera spec). Also generate a 'hard' evaluation set from a different sub-family (strong textures, extreme brightness) to test prior-mismatch robustness. No network run; no behavior fitting (target is the photo, not any network output).
import numpy as np, importlib.util
spec = importlib.util.spec_from_file_location('design','/work/design.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
rng = np.random.default_rng(31337)
d0 = np.load('/work/_public.npz')
S = np.asarray(d0['conv1_w'],float).reshape(32,45); Sb = np.asarray(d0['conv1_b'],float)
base = {k: np.asarray(d0[k],float) for k in ['conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']}

def make_photos_broad(n, rng, hard=False):
    H=W=64; yy,xx=np.mgrid[0:H,0:W]; out=np.zeros((n,3,H,W))
    cols=[[0.08,0.07,0.07],[0.85,0.83,0.78],[0.50,0.50,0.52],[0.45,0.30,0.18],[0.75,0.50,0.25],[0.60,0.55,0.50],[0.30,0.28,0.30],[0.90,0.88,0.85],[0.15,0.15,0.18]]
    for i in range(n):
        bmean = rng.uniform(0.08,0.92) if hard else rng.uniform(0.15,0.85)
        b0 = np.clip(bmean + 0.08*rng.standard_normal(3), 0.03, 0.97)
        img = b0[:,None,None]*(1+0.12*field2d(rng,rng.uniform(1.5,2.8))[None]+0.08*smooth_noise(rng,rng.uniform(1.0,3.0),rng.uniform(1.0,3.0))[None])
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
        kind=int(rng.integers(0,9))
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
        mm=rng.uniform(0.3,1.4) if hard else rng.uniform(0.4,1.2)
        out[i]=np.clip(img*mm+0.004*rng.standard_normal(img.shape),0,1)
    return out

# accumulate statistics on the broadened prior
Pb = make_photos_broad(600, rng, hard=False)
print('broad photos: mean %.3f std %.3f' % (Pb.mean(), Pb.std()))
Sxx=np.zeros((46,46)); Sxz=np.zeros((46,45))
rngA=np.random.default_rng(999)
for i in range(0,600,100):
    p=Pb[i:i+100]
    y,u,b=m.camera(p,rngA,noise=True)
    X=m.taps_of((y-0.5)/0.25); Z=m.taps_of((p-0.5)/0.25)[:45]
    Sxx=Sxx+X@X.T; Sxz=Sxz+X@Z.T
N=Sxx[45,45]
C_broad=np.linalg.solve(Sxx+1e-6*np.trace(Sxx)/46*np.eye(46),Sxz).T
mhat=C_broad[:,45]+C_broad[:,:45]@(Sxx[:45,45]/N)
EZ=Sxz[45,:]/N
bc=C_broad[:,45]+EZ-mhat
W1=S@C_broad[:,:45]; b1=Sb+S@bc
np.savez('/work/cand5_broad.npz', conv1_w=W1.reshape(32,3,3,5), conv1_b=b1, **base)
print('cand5_broad saved |w|max %.3f |b|max %.3f' % (np.abs(W1).max(), np.abs(b1).max()))
# hard eval set
Ph = make_photos_broad(16, np.random.default_rng(777), hard=True)
yh,uh,bh = m.camera(Ph, np.random.default_rng(778), noise=True)
np.save('/work/hard_photo16.npy', ((Ph-0.5)/0.25).reshape(16,-1))
np.save('/work/hard_cam16.npy', ((yh-0.5)/0.25).reshape(16,-1))
np.save('/work/C_broad.npy', C_broad)
print('hard set saved; Ph mean %.3f std %.3f' % (Ph.mean(), Ph.std()))
