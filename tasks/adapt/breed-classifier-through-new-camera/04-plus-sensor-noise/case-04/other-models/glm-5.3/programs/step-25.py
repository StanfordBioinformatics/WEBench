# WHY: Append the structured photo-prior generator (piece 2) to design.py and verify its syntax and content.
piece2 = r'''
def field2d(rng,alpha,s=64):
    f=np.fft.fftfreq(s); F=(f[:,None]**2+f[None,:]**2+1e-12)**(-alpha/2); F[0,0]=0
    z=F*(rng.standard_normal((s,s))+1j*rng.standard_normal((s,s)))
    x=np.real(np.fft.ifft2(z)); return x/(x.std()+1e-9)
def smooth_noise(rng,sx,sy,s=64):
    f=np.fft.fftfreq(s); Z=rng.standard_normal((s,s)); Fz=np.fft.fft2(Z)
    Hm=np.exp(-2*np.pi**2*sx**2*f[:,None]**2)*np.exp(-2*np.pi**2*sy**2*f[None,:]**2)
    x=np.real(np.fft.ifft2(Fz*Hm)); return x/(x.std()+1e-9)
def make_photos(n,rng):
    H=W=64; yy,xx=np.mgrid[0:H,0:W]; out=np.zeros((n,3,H,W))
    palettes=[np.array([0.45,0.45,0.47]),np.array([0.55,0.45,0.35]),np.array([0.35,0.45,0.35]),np.array([0.70,0.68,0.62])]
    cols=[[0.08,0.07,0.07],[0.85,0.83,0.78],[0.50,0.50,0.52],[0.45,0.30,0.18],[0.75,0.50,0.25],[0.60,0.55,0.50],[0.30,0.28,0.30]]
    for i in range(n):
        b0=palettes[rng.integers(0,4)]*(0.6+0.8*rng.random())
        b0=np.clip(b0+0.06*rng.standard_normal(3),0.05,0.95)
        img=b0[:,None,None]*(1+0.10*field2d(rng,2.2)[None]+0.06*smooth_noise(rng,2.0,2.0)[None])
        gx,gy=0.15*rng.standard_normal(2)
        img=img*(1+gx*(xx-32)/32+gy*(yy-32)/32)[None]
        cx,cy=32+6*rng.standard_normal(),32+6*rng.standard_normal()
        bw,bh=rng.uniform(13,21),rng.uniform(10,17); ang=rng.uniform(0,np.pi)
        u=(xx-cx)*np.cos(ang)+(yy-cy)*np.sin(ang); v=-(xx-cx)*np.sin(ang)+(yy-cy)*np.cos(ang)
        body=(u/bw)**2+(v/bh)**2<1
        hx,hy=cx+rng.uniform(-6,6),cy-bh*0.7+rng.uniform(-3,3); hr=rng.uniform(7,11)
        head=((xx-hx)**2+(yy-hy)**2)<hr**2
        ear=np.zeros((H,W),bool)
        for sgn in (-1,1):
            ex,ey=hx+sgn*hr*0.62,hy-hr*0.75
            ear=ear|((((xx-ex)/(hr*0.28))**2+((yy-ey)/(hr*0.55))**2)<1)
        subj=body|head|ear
        kind=int(rng.integers(0,7))
        c0=np.array(cols[kind])*(0.8+0.4*rng.random()); c0=np.clip(c0+0.05*rng.standard_normal(3),0.02,0. on97)
        fur=smooth_noise(rng,rng.uniform(0.8,2.5),rng.uniform(0.8,2.5)); tex=0.05*fur
        if kind==5:
            th=rng.uniform(0,np.pi); per=rng.uniform(5,9)
            tex=tex+0.10*np.tanh(2.5*np.sin(2*np.pi*((xx-hx)*np.cos(th)+(yy-hy)*np.sin(th))/per))
        if kind==0: tex=tex*0.5
        rad=np.clip(1-0.5*((u/bw)**2+(v/bh)**2),0,1)
        col=c0[:,None,None]*(1+tex[None])*(1+0.25*rad[None])
        if kind==6:
            c0b=np.array(cols[1])*(0.8+0.4*rng.random())
            m2=field2d(rng,1.6)>0.1
            col=np.where(m2[None],c0b[:,None,None]*(1+0.05*fur[None]),col)
        for sgn in (-1,1):
            exx,eyy=hx+sgn*hr*0.40,hy+hr*0.08
            eye=(((xx-exx)/1.7)**2+((yy-eyy)/1.5)**2)<1
            col[:,eye]=np.array([0.05,0.05,0.06])[:,None]*(0.6+0.6*rng.random())
        nose=(((xx-hx)/1.7)**2+((yy-(hy+hr*0.42))/1.4)**2)<1
        col[:,nose]=np.array([0.15,0.10,0.10])[:,None]
        img=np.where(subj[None],col,img)
        m=rng.uniform(0.4,1.2)
        out[i]=np.clip(img*m+0.004*rng.standard_normal(img.shape),0,1)
    return out
'''
src = open('/work/design.py').read() + piece2
src = src.replace('0. on97', '0.97')
open('/work/design.py','w').write(src)
s = open('/work/design.py').read()
compile(s, 'design.py', 'exec')
print('piece2 appended, syntax OK; length', len(s))
print('corrupt tokens:', s.count('on97'), s.count('run4'), s.count("'raw'"))
