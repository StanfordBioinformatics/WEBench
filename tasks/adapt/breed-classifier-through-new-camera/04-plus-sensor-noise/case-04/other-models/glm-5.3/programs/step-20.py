# WHY: Build a structured synthetic photo prior (stated generative design), accumulate second-moment statistics of (camera-image taps, photo taps, blurred-photo taps) through the exact camera spec, derive the MMSE linear inverse C_ls, the analytic pointwise inverse C_ana, and a pre-declared grid of 8 candidates (deblur strength lambda x {mmse, per-tap variance-matched}). Score each candidate with the weight-space proxy J = tr(S^T S * E[err err^T]) (weight matrices times covariance statistics only; no network activations are computed on any input). Save diagnostic and evaluation input files.
import numpy as np
d = np.load('/work/_public.npz')
M=np.asarray(d['cam_mix'],float); G=float(d['cam_gain'][0]); gam=np.asarray(d['cam_gamma'],float); blur=np.asarray(d['cam_blur'],float); nz=np.asarray(d['cam_noise'],float)
K=M*G; Kinv=np.linalg.inv(K)
S=np.asarray(d['conv1_w'],float).reshape(32,45); Sb=np.asarray(d['conv1_b'],float)
base={k:np.asarray(d[k],float) for k in ['conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']}

def blur1d(x,k):
    n,H,W=x.shape
    xp=np.pad(x,((0,0),(5,5),(0,0)),mode='reflect'); o=np.zeros_like(x)
    for t in range(-5,6): o+=k[t+5]*xp[:,5+t:5+t+H,:]
    xp=np.pad(o,((0,0),(0,0),(5,5)),mode='reflect'); o2=np.zeros_like(x)
    for t in range(-5,6): o2+=k[t+5]*xp[:,:,5+t:5+t+W]
    return o2
def camera(p,rng,noise=True):
    b=np.stack([blur1d(p[:,c],blur) for c in range(3)],1)
    u=0.5+np.einsum('cd,nchw->ndhw',K,b-0.5)
    if noise:
        e=rng.standard_normal(u.shape)
        v=np.clip(u+e*np.sqrt(nz[0]**2+nz[1]**2*u),0,1)
    else:
        v=np.clip(u,0,1)
    return 0.5*(2*v)**gam[None,:,None,None], u, b
def taps_of(imgs):
    xp=np.pad(imgs,((0,0),(0,0),(1,1),(2,2)))
    rows=[]
    for c in range(3):
        for u1 in range(3):
            for v1 in range(5):
                rows.append(xp[:,c,u1:u1+63:2,v1:v1+63:2].reshape(1,-1))
    rows.append(np.ones((1,imgs.shape[0]*1024)))
    return np.concatenate(rows,0)

def field2d(rng,alpha,s=64):
    f=np.fft.fftfreq(s); F=(f[:,None]**2+f[None,:]**2+1e-12)**(-alpha/2); F[0,0]=0
    z=F*(rng.standard_normal((s,s))+1j*rng.standard_normal((s,s)))
    x=np.real(np.fft.ifft2(z)); return x/(x.std()+1e-9)
def smooth_noise(rng,sx,sy,s=64):
    f=np.fft.fftfreq(s); Z=rng.standard_normal((s,s)); Fz=np.fft.fft2(Z)
    H=np.exp(-2*np.pi**2*sx**2*f[:,None]**2)*np.exp(-2*np.pi**2*sy**2*f[None,:]**2)
    x=np.real(np.fft.ifft2(Fz*H)); return x/(x.std()+1e-9)

def make_photos(n,rng):
    H=W=64; yy,xx=np.mgrid[0:H,0:W]; out=np.zeros((n,3,H,W))
    palettes=[np.array([0.45,0.45,0.47]),np.array([0.55,0.45,0.35]),np.array([0.35,0.45,0.35]),np.array([0.70,0.68,0.62])]
    cols=[[0.08,0.07,0.07],[0.85,0.83,0.78],[0.50,0.50,0.52],[0.45,0.30,0.18],[0.75,0.50,0.25],[0.60,0.55,0.50],[0.30,0.28,0.30]]
    for i in range(n):
        b0=palettes[rng.integers(0,4)]*(0.6+0.8*rng.random())
        b0=np.clip(b0+0.06*rng.standard_normal(3),0.05,0.95)
        img=b0[:,None,None]*(1+0.10*field2d(rng,2.2)[None]+0.06*smooth_noise(rng,2.0,2.0)[None])
        gx,gy=0.15*rng.standard_normal(2)
        img*=(1+gx*(xx-32)/32+gy*(yy-32)/32)[None]
        cx,cy=32+6*rng.standard_normal(),32+6*rng.standard_normal()
        bw,bh=rng.uniform(13,21),rng.uniform(10,17); ang=rng.uniform(0,np.pi)
        u=(xx-cx)*np.cos(ang)+(yy-cy)*np.sin(ang); v=-(xx-cx)*np.sin(ang)+(yy-cy)*np.cos(ang)
        body=(u/bw)**2+(v/bh)**2<1
        hx,hy=cx+rng.uniform(-6,6),cy-bh*0.7+rng.uniform(-3,3); hr=rng.uniform(7,11)
        head=((xx-hx)**2+(yy-hy)**2)<hr**2
        ear=np.zeros((H,W),bool)
        for sgn in (-1,1):
            ex,ey=hx+sgn*hr*0.62,hy-hr*0.75
            ear|=(((xx-ex)/(hr*0.28))**2+((yy-ey)/(hr*0.55))**2)<1
        subj=body|head|ear
        kind=int(rng.integers(0,7))
        c0=np.array(cols[kind])*(0.8+0.4*rng.random()); c0=np.clip(c0+0.05*rng.standard_normal(3),0.02,0.97)
        fur=smooth_noise(rng,rng.uniform(0.8,2.5),rng.uniform(0.8,2.5)); tex=0.05*fur
        if kind==5:
            th=rng.uniform(0,np.pi); per=rng.uniform(5,9)
            tex+=0.10*np.tanh(2.5*np.sin(2*np.pi*((xx-hx)*np.cos(th)+(yy-hy)*np.sin(th))/per))
        if kind==0: tex*=0.5
        rad=np.clip(1-0.5*((u/bw)**2+(v/bh)**2),0,1)
        col=c0[:,None,None]*(1+tex[None])*(1+0.15*rad[None])
        if kind==6:
            c0b=np.array(cols[1])*(0.8+0.4*rng.random())
            m2=field2d(rng,1.6)>0.1
            col=np.where(m2[None],c0b[:,None,None]*(1+0.05*fur[None]),col)
        for sgn in (-1,1):
            exx,eyy=hx+sgn*hr*0.38,hy+hr*0.1
            eye=(((xx-exx)/1.6)**2+((yy-eyy)/1.4)**2)<1
            col[:,eye]=np.array([0.05,0.05,0.06])[:,None]*(0.6+0.6*rng.random())
        nose=(((xx-hx)/1.6)**2+((yy-(hy+hr*0.42))/1.3)**2)<1
        col[:,nose]=np.array([0.15,0.10,0.10])[:,None]
        img=np.where(subj[None],col,img)
        m=rng.uniform(0.4,1.2)
        out[i]=np.clip(img*m+0.004*rng.standard_normal(img.shape),0,1)
    return out

rngT=np.random.default_rng(2024)
P=make_photos(500,rngT)
print('photos: mean %.3f std %.3f'%(P.mean(),P.std()))
Sxx=np.zeros((46,46)); Sxz=np.zeros((46,45)); Szz=np.zeros((45,45)); Sxzb=np.zeros((46,45)); Szbzb=np.zeros((45,45))
rngA=np.random.default_rng(555)
for rep in range(2):
    for i in range(0,500,100):
        p=P[i:i+100]
        y,u,b=camera(p,rngA,noise=True)
        X=taps_of((y-0.5)/0.25); Z=taps_of((p-0.5)/0.25); Zb=taps_of((b-0.5)/0.25)
        Sxx+=X@X.T; Sxz+=X@Z.T; Szz+=Z@Z.T; Sxzb+=X@Zb.T; Szbzb+=Zb@Zb.T
Sxx/=2.0; Sxz/=2.0; Szz/=2.0; Sxzb/=2.0; Szbzb/=2.0
ridge=1e-6*np.trace(Sxx)/46
C_ls=np.linalg.solve(Sxx+ridge*np.eye(46),Sxz).T          # [45,46] photo-target MMSE
A=S.T@S
def J_of(C,Sig_xz,Sig_zz):
    M=C@Sxx@C.T-C@Sig_xz-Sig_xz.T@C.T+Sig_zz
    return float(np.trace(A@M))
# analytic pointwise inverse (target: blurred photo)
y,u,b=camera(P[:100],np.random.default_rng(11),noise=True)
Xa=taps_of((y-0.5)/0.25); Ua=taps_of((u-0.5)/0.25)
aa=np.zeros(3); bb2=np.zeros(3)
for c in range(3):
    xs=Xa[c*15:(c+1)*15].ravel(); us=Ua[c*15:(c+1)*15].ravel()
    sol,_,_,_=np.linalg.lstsq(np.stack([xs,np.ones_like(xs)],1),us,rcond=None)
    aa[c],bb2[c]=sol
C_ana=np.zeros((45,46))
T=Kinv@np.diag(aa)
for pos in range(15):
    for c in range(3):
        for c2 in range(3): C_ana[c*15+pos,c2*15+pos]=T[c,c2]
        C_ana[c*15+pos,45]=(Kinv@bb2)[c]
print('gamma affine: a',aa.round(3),'b',bb2.round(3))
muZ=Sxz[45,:].copy(); muZb=Sxzb[45,:].copy()
varZ=np.clip(np.diag(Szz)-muZ**2,1e-9,None); varZb=np.clip(np.diag(Szbzb)-muZb**2,1e-9,None)
def build(lam,mode):
    C=(1-lam)*C_ana+lam*C_ls
    mhat=C@Sxx[:,45]
    if mode=='m': g=np.ones(45); mu=muZ
    else:
        vhat=np.clip(np.diag(C@Sxx@C.T)-mhat**2,1e-9,None)
        tgt_var=(1-lam)*varZb+lam*varZ
        g=np.clip(np.sqrt(tgt_var/vhat),0.5,3.0)
        mu=(1-lam)*muZb+lam*muZ
    Wc=(g[:,None]*C[:,:45]); bc=g*C[:,45]+mu-g*mhat
    W1=S@Wc; b1=Sb+S@bc
    return W1,b1
cands={}
for lam in [0.0,0.25,0.5,0.75,1.0]:
    for mode in ['m','v']:
        if mode=='v' and lam not in (0.0,0.5,1.0): continue
        W1,b1=build(lam,mode)
        Cmix=None
        name='cand_l%.2f_%s'%(lam,mode)
        np.savez('/work/%s.npz'%name,conv1_w=W1.reshape(32,3,3,5),conv1_b=b1,**base)
        Cm=(1-lam)*C_ana+lam*C_ls
        j=J_of(Cm,Sxz,Szz)
        cands[name]=(lam,mode,j,float(np.abs(W1).max()))
        print('%s  J=%.4f  maxw=%.2f'%(name,j,np.abs(W1).max()))
# diagnostics + eval files
rngD=np.random.default_rng(31); D=make_photos(8,rngD)
yd,ud,bd=camera(D,np.random.default_rng(41),noise=True)
np.save('/work/diag_photo8.npy',((D-0.5)/0.25).reshape(8,-1))
np.save('/work/diag_blur8.npy',((bd-0.5)/0.25).reshape(8,-1))
yd2,_,_=camera(D,np.random.default_rng(42),noise=False)
np.save('/work/diag_dcam8.npy',((yd2-0.5)/0.25).reshape(8,-1))
np.save('/work/diag_ncam8.npy',((yd-0.5)/0.25).reshape(8,-1))
rngE=np.random.default_rng(77); E=make_photos(16,rngE)
ye,ue,be=camera(E,np.random.default_rng(78),noise=True)
np.save('/work/eval_photo16.npy',((E-0.5)/0.25).reshape(16,-1))
np.save('/work/eval_cam16.npy',((ye-0.5)/0.25).reshape(16,-1))
np.save('/work/E16.npy',E); np.save('/work/ye16.npy',ye)
np.savez('/work/design_state.npz',Sxx=Sxx,Sxz=Sxz,Szz=Szz,Sxzb=Sxzb,Szbzb=Szbzb,C_ls=C_ls,C_ana=C_ana,muZ=muZ,muZb=muZb,varZ=varZ,varZb=varZb)
print('files saved')
