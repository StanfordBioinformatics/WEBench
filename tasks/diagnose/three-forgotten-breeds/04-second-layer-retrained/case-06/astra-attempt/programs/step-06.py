# WHY: Generate a fixed bank of breed-inspired portraits from geometry and procedural texture only.
# No network outputs, activations, external images, or models are used.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from pathlib import Path
S=128
yy,xx=np.mgrid[:S,:S].astype(float)
# coat, head width/height, ear kind, fur length, muzzle color, eye color
specs=[
([.79,.75,.65],.88,1.04,'cat',.7,[.24,.21,.19],[.37,.62,.83]),
([.57,.33,.18],1.00,1.00,'fold',.12,[.16,.13,.12],[.33,.22,.12]),
([.40,.43,.46],1.08,1.00,'cat',.35,[.46,.48,.49],[.70,.47,.16]),
([.66,.46,.27],.82,.96,'large',.10,[.63,.47,.32],[.29,.21,.14]),
([.66,.43,.19],.91,1.08,'long',.85,[.65,.45,.24],[.32,.22,.13]),
([.79,.77,.71],.84,1.13,'drop',.12,[.36,.25,.20],[.37,.26,.17]),
([.50,.50,.47],1.08,1.04,'point',1.0,[.21,.22,.21],[.28,.22,.16]),
([.55,.37,.20],1.03,1.10,'drop',.75,[.16,.14,.12],[.32,.24,.15]),
([.11,.11,.105],.79,1.04,'large',.12,[.44,.28,.15],[.30,.22,.14]),
([.12,.115,.105],1.10,1.10,'drop',.85,[.12,.115,.105],[.28,.20,.13]),
([.76,.52,.26],1.04,.99,'point',1.05,[.74,.56,.35],[.26,.20,.14]),
([.70,.58,.41],1.09,.90,'fold',.10,[.15,.13,.115],[.31,.23,.16]),
([.40,.43,.45],.89,1.04,'cat',.20,[.44,.47,.48],[.48,.67,.27]),
([.88,.87,.80],1.05,1.03,'point',1.0,[.86,.85,.79],[.26,.22,.17]),
([.62,.54,.52],.82,1.08,'largecat',0.0,[.65,.56,.54],[.48,.62,.30]),
([.74,.65,.49],1.02,1.11,'fold',1.15,[.72,.64,.51],[.32,.25,.18])
]
def portrait(j,n):
    rng=np.random.default_rng(918200+n*103) # matched nuisance variation across breeds
    coat,hw,hh,ear,fur,muz,iris=specs[j]
    coat=np.array(coat); muz=np.array(muz); iris=np.array(iris)
    variant=rng.random()
    if j==2 and variant<.12: coat=np.array([.71,.60,.44]); muz=coat*1.03
    if j==3 and variant<.25: coat=np.array([.30,.22,.17]); muz=coat*1.2
    if j==4 and variant<.25: coat=np.array([.18,.15,.13]); muz=coat*1.2
    if j==10 and variant<.35: coat=np.array([.87,.81,.68]); muz=coat*.98
    if j==11 and variant<.12: coat=np.array([.17,.16,.145]); muz=coat*.8
    if j==14 and variant<.35: coat=np.array([.46,.46,.46]); muz=coat*1.04
    scale=rng.uniform(.84,1.12)
    cx=rng.uniform(59,69); cy=rng.uniform(50,61)
    theta=rng.uniform(-.10,.10)
    X=(xx-cx)*np.cos(theta)+(yy-cy)*np.sin(theta)
    Y=-(xx-cx)*np.sin(theta)+(yy-cy)*np.cos(theta)
    X/=scale; Y/=scale
    rX=29*hw; rY=34*hh
    bgpal=np.array([[.31,.39,.24],[.54,.52,.47],[.68,.65,.56],[.38,.39,.39],[.40,.49,.36]])
    bg=bgpal[n%len(bgpal)]
    smooth=gaussian_filter(rng.normal(size=(S,S)),10)
    smooth/=smooth.std()
    fine=gaussian_filter(rng.normal(size=(S,S)),.65)
    image=np.clip(bg[None,None,:]+.065*smooth[:,:,None]+.022*fine[:,:,None],0,1)
    ft=gaussian_filter(rng.normal(size=(S,S)),(.4,1.0))
    ft/=ft.std()
    ft2=gaussian_filter(rng.normal(size=(S,S)),(1.8,.55))
    ft2/=ft2.std()
    coarse=gaussian_filter(rng.normal(size=(S,S)),3)
    coarse/=coarse.std()
    light=rng.uniform(-.4,.4)
    def blob(x,y,rx,ry,color,rough=fur,opacity=1.,tilt=0.,texture=True):
        nonlocal image
        dx=X-x; dy=Y-y
        bx=dx*np.cos(tilt)+dy*np.sin(tilt); by=-dx*np.sin(tilt)+dy*np.cos(tilt)
        q=(bx/rx)**2+(by/ry)**2
        if rough>0: q=q+.035*rough*ft+.025*rough*coarse
        a=np.clip((1-q)*min(rx,ry)*.55+.5,0,1)*opacity
        z=np.sqrt(np.maximum(1-q,0))
        sh=.67+.33*z+light*bx/rx-.10*by/ry
        c=np.array(color)
        if c.ndim==1: c=np.broadcast_to(c,(S,S,3))
        tex=(.025+.025*rough)*ft+(.012+.018*rough)*ft2+.02*coarse if texture else 0.
        rgb=c*sh[:,:,None]+np.asarray(tex)[...,None] if np.ndim(tex) else c*sh[:,:,None]
        image=image*(1-a[:,:,None])+rgb*a[:,:,None]
    # shoulders/chest behind the head
    blob(0,60,rX*1.57,45,coat,fur)
    if j in [0,1,5]:
        blob(0,65,rX*.72,39,np.minimum(coat*1.25+.10,.94),fur)
    # ears behind head
    earcolor=coat*.83
    if j==0: earcolor=np.array([.26,.23,.21])
    if j in [1,11]: earcolor=coat*.45
    if j==5: earcolor=np.array([.28,.20,.16])
    if ear in ['long','drop','fold']:
        ex=rX*.92
        ey=0 if ear=='long' else -8
        erx=10 if ear=='long' else 11
        ery=34 if ear=='long' else (25 if ear=='drop' else 16)
        for sign in [-1,1]:
            blob(sign*ex,ey,erx,ery,earcolor,fur+.2,tilt=sign*-.15)
    else:
        size={'cat':(12,21),'point':(12,22),'large':(16,31),'largecat':(16,32)}[ear]
        for sign in [-1,1]:
            ex=sign*rX*.69; ey=-rY*.84
            exd=(X-ex)*sign
            yd=(Y-ey)
            taper=np.clip((yd+size[1])/(2*size[1]),0,1)
            halfwidth=size[0]*taper
            a=np.clip((halfwidth-np.abs(exd))*.8+.5,0,1)*np.clip((size[1]-yd)*.8+.5,0,1)
            a*=np.clip((yd+size[1])*.8+.5,0,1)
            rgb=np.broadcast_to(earcolor,(S,S,3)).copy()+.022*ft[:,:,None]
            image=image*(1-a[:,:,None])+rgb*a[:,:,None]
            blob(ex,ey+4,size[0]*.48,size[1]*.63,
                 coat*np.array([.85,.63,.64]),rough=.05,opacity=.65)
    # face coat pattern
    color=np.broadcast_to(coat,(S,S,3)).copy()
    if j==0:
        m=np.exp(-((X/(rX*.83))**2+((Y-3)/(rY*.95))**2)*1.25)
        color=color*(1-m[:,:,None]) + np.array([.30,.27,.25])*m[:,:,None]
    if j==5:
        # liver head with white blaze, and ticking
        color[:]=np.array([.31,.23,.19])
        stripe=np.exp(-(X/5.0)**2)*.9
        color=color*(1-stripe[:,:,None])+np.array([.86,.84,.78])*stripe[:,:,None]
    if j==6:
        color*= (1-.31*np.clip((-Y/rY),0,1))[:,:,None]
    if j==8:
        for sign in [-1,1]:
            p=np.exp(-((X-sign*rX*.42)/6)**2-((Y+10)/4)**2)
            color=color*(1-p[:,:,None])+np.array([.52,.31,.16])*p[:,:,None]
    if j in [1,7,11]:
        p=np.exp(-((X/(rX*.68))**4+((Y-11)/(rY*.66))**4))
        color=color*(1-p[:,:,None])+muz*p[:,:,None]
    blob(0,0,rX,rY,color,fur)
    # cheek/muzzle pads
    iscat=j in [0,2,12,14]
    flat=j in [1,11]
    my=13 if iscat else (13 if flat else 20)
    mx=7 if iscat else (9 if flat else 8)
    mrx=10 if iscat else (12 if flat else 11)
    mry=8 if iscat else (10 if flat else 13)
    for sign in [-1,1]:
        blob(sign*mx,my,mrx,mry,muz,fur*.6)
    # eyes: dark rims, small irises, pupils and highlights
    ey=-5 if not flat else -3
    ex=rX*(.46 if not flat else .51)
    for sign in [-1,1]:
        blob(sign*ex,ey,6.0,4.5,coat*.31,.05,texture=False)
        blob(sign*ex,ey,4.7,3.5,iris,.0,texture=False)
        blob(sign*ex,ey,.9 if iscat else 2.6,3.1 if iscat else 2.7,[.035,.035,.033],0,texture=False)
        blob(sign*ex-1.0,ey-1.2,.85,.75,[.85,.85,.80],0,opacity=.85,texture=False)
    # nose, nostrils and mouth
    ny=my-3 if iscat else my+1
    nrx=4.0 if iscat else (7.0 if flat else 6.2)
    nose=[.35,.22,.22] if iscat and j!=0 else [.075,.072,.067]
    blob(0,ny,nrx,3.5 if iscat else 4.8,nose,0,texture=False)
    for sign in [-1,1]:
        blob(sign*nrx*.58,ny+.6,1.25,.8,[.025,.025,.023],0,texture=False)
    mouth=np.exp(-((Y-(ny+6+.08*X**2))/.65)**2)*np.exp(-(X/(mrx*1.0))**4)*.45
    image=image*(1-mouth[:,:,None])+np.array([.13,.12,.11])*mouth[:,:,None]
    if j in [11,14]:
        for k in range(3):
            line=np.exp(-((Y-(-18+k*4+.007*X**2))/.55)**2)*np.exp(-(X/(rX*.65))**6)*.12
            image*=1-line[:,:,None]
    if iscat:
        for sign in [-1,1]:
            for k in [-1,0,1]:
                d=Y-(my+4+k*2+(X-sign*9)*sign*(.08+k*.09))
                whisk=np.exp(-(d/.28)**2)*((X*sign>9)&(X*sign<rX*1.35))*.30
                image=image*(1-whisk[:,:,None])+.75*whisk[:,:,None]
    if j==15:
        # overhanging shag on forehead
        a=np.clip(((-Y-4+5*coarse)/12),0,.75)*np.clip(1-(X/(rX*.9))**4,0,1)
        image=image*(1-a[:,:,None])+(coat*(.85+.08*ft[:,:,None]))*a[:,:,None]
    # photographic softening, exposure and small sensor grain
    image=gaussian_filter(image,(rng.uniform(.3,.65),)*2+(0,))
    image=image*rng.uniform(.83,1.13)+rng.uniform(-.035,.035)
    image+=rng.normal(0,.009,size=image.shape)
    image=np.clip(image,0,1).reshape(64,2,64,2,3).mean((1,3))
    return ((image.transpose(2,0,1)-.5)/.25).astype(np.float32)
imgs=np.array([portrait(j,n) for n in range(32) for j in range(16)])
np.save('/work/portraits.npy',imgs)
for n in range(32): np.save(f'/work/portraits_{n}.npy',imgs[n*16:(n+1)*16])
print("Saved",imgs.shape,"portraits, with label order 0..15 in every batch.")
