# WHY: Build a breed-signature photo prior: 12 appearance families matching the visual signatures of the 12 breeds (solid black, white, cream+points, tricolor, patches, masks, ticked, blue-gray, etc.), with per-class color/texture/mask patterns. Then (1) accumulate camera/photo tap statistics on it and fit the tap-constrained MMSE restoration C_breed, (2) compose with source conv1 into a candidate, (3) generate a 16-image eval set with fresh noise. Camera-spec simulation and weight algebra only; the source network is not run here and no behavior is fitted.
import numpy as np, importlib.util
spec = importlib.util.spec_from_file_location('design','/work/design.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
field2d = m.field2d; smooth_noise = m.smooth_noise
d0 = np.load('/work/_public.npz')
S = np.asarray(d0['conv1_w'],float).reshape(32,45); Sb = np.asarray(d0['conv1_b'],float)
base = {k: np.asarray(d0[k],float) for k in ['conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']}

def breed_photo(rng):
    H=W=64; yy,xx=np.mgrid[0:H,0:W]
    cls = int(rng.integers(0,12))
    # geometry: subject blob + head + ears + eyes + nose
    cx,cy=32+7*rng.standard_normal(),32+7*rng.standard_normal()
    bw,bh=rng.uniform(12,22),rng.uniform(10,18); ang=rng.uniform(0,np.pi)
    u=(xx-cx)*np.cos(ang)+(yy-cy)*np.sin(ang); v=-(xx-cx)*np.sin(ang)+(yy-cy)*np.cos(ang)
    body=(u/bw)**2+(v/bh)**2<1
    hx,hy=cx+rng.uniform(-6,6),cy-bh*0.7+rng.uniform(-3,3); hr=rng.uniform(7,11)
    head=((xx-hx)**2+(yy-hy)**2)<hr**2
    ear=np.zeros((H,W),bool)
    erect = rng.random()<0.5
    for sgn in (-1,1):
        ex,ey=hx+sgn*hr*0.62,hy-hr*(0.75 if erect else 0.35)
        ear=ear|((((xx-ex)/(hr*0.26 if erect else hr*0.5))**2+((yy-ey)/(hr*0.6 if erect else hr*0.28))**2)<1)
    subj=body|head|ear
    # background
    bgm=rng.uniform(0.15,0.8); bg=np.clip(bgm+0.05*rng.standard_normal(3),0.03,0.95)
    img=bg[:,None,None]*(1+0.08*field2d(rng,2.2)[None]+0.05*smooth_noise(rng,1.5,1.5)[None])
    gx,gy=0.15*rng.standard_normal(2)
    img=img*(1+gx*(xx-32)/32+gy*(yy-32)/32)[None]
    fur=smooth_noise(rng,rng.uniform(0.7,2.5),rng.uniform(0.7,2.5))
    def tint(base_c, spread=0.05):
        c0=np.clip(np.array(base_c)*(0.85+0.3*rng.random())+spread*rng.standard_normal(3),0.01,0.98)
        return c0
    col=np.zeros((3,H,W))
    if cls==0:   # Abyssinian: ruddy ticked
        c=tint([0.55,0.38,0.25]); col=c[:,None,None]*(1+0.12*fur[None])
    elif cls==1: # Basset: tricolor
        cw=tint([0.85,0.82,0.75],0.03); cb=tint([0.10,0.10,0.12],0.02); ct=tint([0.6,0.45,0.25])
        col[:]=cw[:,None,None]*(1+0.08*fur[None])
        msk=(field2d(rng,1.5)>0.15); col[:,msk]=cb[:,None]*(1+0.10*fur[None][msk])
        tan=(body)&((u/bw)**2+(v/bh)**2>0.35)&(field2d(rng,1.8)>-0.2)
        col[:,tan]=ct[:,None]*(1+0.10*fur[None][tan])
    elif cls==2: # Bombay: black
        c=tint([0.08,0.08,0.09],0.02); col=c[:,None,None]*(1+0.35*fur[None])
    elif cls==3: # Boxer: fawn + black mask
        c=tint([0.66,0.5,0.35]); col=c[:,None,None]*(1+0.08*fur[None])
        mk=(((xx-hx)/ (hr*0.75))**2+((yy-(hy+hr*0.25))/(hr*0.75))**2)<1
        cm=tint([0.16,0.12,0.10],0.02); col[:,mk]=cm[:,None]*(1+0.1*fur[None][mk])
    elif cls==4: # British Shorthair: blue-gray
        c=tint([0.45,0.5,0.58]); col=c[:,None,None]*(1+0.10*fur[None])
    elif cls==5: # Keeshond: silver shaded
        c=tint([0.55,0.55,0.58]); col=c[:,None,None]*(1+0.18*fur[None])
    elif cls==6: # Persian: cream/white longhair
        c=tint([0.88,0.85,0.78],0.03); col=c[:,None,None]*(1+0.07*fur[None])
    elif cls==7: # Pug: fawn + black mask, wrinkles
        c=tint([0.72,0.56,0.40]); col=c[:,None,None]*(1+0.10*fur[None])
        mk=(((xx-hx)/(hr*0.8))**2+((yy-(hy+hr*0.2))/(hr*0.8))**2)<1
        cm=tint([0.12,0.10,0.10],0.02); col[:,mk]=cm[:,None]*(1+0.1*fur[None][mk])
    elif cls==8: # Saint Bernard: white + orange patches
        c=tint([0.9,0.88,0.85],0.03); col=c[: ,None,None]*(1+0.06*fur[None])
        pa=field2d(rng,1.4)>0.3
        cp=tint([0.6,0.35,0.2],0.05); col[:,pa]=cp[:,None]*(1+0.12*fur[None][pa])
    elif cls==9: # Samoyed: white
        c=tint([0.95,0.94,0.90],0.02); col=c[:,None,None]*(1+0.06*fur[None])
    elif cls==10: # Siamese: cream body + dark points
        c=tint([0.85,0.78,0.68],0.03); col=c[:,None,None]*(1+0.06*fur[None])
        pts=ear|(((xx-hx)**2+(yy-hy)**2)<(hr*0.8)**2)
        pts=pts|(body&(((u/bw)**2+(v/bh)**2)>0.45))
        cp=tint([0.28,0.22,0.20],0.03); col[:,pts]=cp[:,None]*(1+0.12*fur[None][pts])
    else:        # Sphynx: pinkish gray
        c=tint([0.70,0.55,0.50]); col=c[:,None,None]*(1+0.25*fur[None])
    rad=np.clip(1-0.4*((u/bw)**2+(v/bh)**2),0,1)
    col=col*(1+0.18*rad[None])
    for sgn in (-1,1):
        exx,eyy=hx+sgn*hr*0.38,hy+hr*0.08
        eye=(((xx-exx)/1.7)**2+((yy-eyy)/1.5)**2)<1
        col[:,eye]=np.array([0.06,0.06,0.07])[:,None]*(0.7+0.5*rng.random())
    nose=(((xx-hx)/1.6)**2+((yy-(hy+hr*0.42))/1.3)**2)<1
    col[:,nose]=np.array([0.16,0.11,0.11])[:,None]
    img=np.where(subj[None],col,img)
    mm=rng.uniform(0.5,1.15)
    return np.clip(img*mm+0.004*rng.standard_normal(img.shape),0,1), cls

def make_breed(n, rng):
    out=np.zeros((n,3,64,64)); ys=np.zeros(n,int)
    for i in range(n):
        out[i],ys[i]=breed_photo(rng)
    return out, ys

rng=np.random.default_rng(20240501)
Pb, yb = make_breed(480, rng)
print('breed photos: mean %.3f std %.3f  classes %s' % (Pb.mean(), Pb.std(), np.bincount(yb, minlength=12)))
Sxx=np.zeros((46,46)); Sxz=np.zeros((46,45))
rngA=np.random.default_rng(1357)
for i in range(0,480,80):
    p=Pb[i:i+80]
    y,u,b=m.camera(p,rngA,noise=True)
    X=m.taps_of((y-0.5)/0.25); Z=m.taps_of((p-0.5)/0.25)[:45]
    Sxx=Sxx+X@X.T; Sxz=Sxz+X@Z.T
N=Sxx[45,45]
C_breed=np.linalg.solve(Sxx+1e-6*np.trace(Sxx)/46*np.eye(46),Sxz).T
EX=Sxx[:45,45]/N; EZ=Sxz[45,:]/N
mhat=C_breed[:,45]+C_breed[:,:45]@EX
bc=C_breed[:,45]+EZ-mhat
W1=S@C_breed[:,:45]; b1=Sb+S@bc
np.savez('/work/cand7_breed.npz', conv1_w=W1.reshape(32,3,3,5), conv1_b=b1, **base)
print('cand7_breed saved |w|max %.3f |b|max %.3f' % (np.abs(W1).max(), np.abs(b1).max()))
# eval set with fresh noise
rngE=np.random.default_rng(60613)
E, yE = make_breed(16, rngE)
ye,ue,be = m.camera(E, np.random.default_rng(60614), noise=True)
np.save('/work/breed_photo16.npy', ((E-0.5)/0.25).reshape(16,-1))
np.save('/work/breed_cam16.npy', ((ye-0.5)/0.25).reshape(16,-1))
np.save('/work/breed_labels.npy', yE)
# restoration diagnostics
Xt=m.taps_of((ye-0.5)/0.25); Zt=m.taps_of((E-0.5)/0.25)[:45]
err=C_breed[:,:45]@Xt[:45]+C_breed[:,45:46]-Zt
print('breed-restoration RMSE %.4f (target std %.3f)' % (np.sqrt((err**2).mean()), Zt.std()))
np.save('/work/C_breed.npy', C_breed)
