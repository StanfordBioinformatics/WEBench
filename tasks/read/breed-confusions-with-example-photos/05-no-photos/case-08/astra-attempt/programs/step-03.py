# WHY: Construct fixed procedural input probes from general breed appearance knowledge.
# This code neither reads network weights nor computes network outputs/activations.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
import json

N = 128
yy, xx = np.mgrid[0:N, 0:N]
names = ["Abyssinian","Bengal","Chihuahua","Egyptian Mau",
         "Japanese Chin","Maine Coon","Pomeranian","Yorkshire Terrier"]

def smooth_noise(rng, sigma):
    z = gaussian_filter(rng.normal(size=(N,N)), sigma)
    return z / (z.std()+1e-8)

def ellipse(x,y,cx,cy,rx,ry):
    return 1-((x-cx)/rx)**2-((y-cy)/ry)**2

def triangle(x,y,a,b,c):
    vals=[]
    orient=np.cross(np.subtract(b,a),np.subtract(c,a))
    for p,q in [(a,b),(b,c),(c,a)]:
        vx,vy=np.subtract(q,p)
        vals.append(np.sign(orient)*(vx*(y-p[1])-vy*(x-p[0]))/(np.hypot(vx,vy)+1e-8))
    return np.minimum.reduce(vals)

def make_probe(j,s):
    rng=np.random.default_rng(492781+s*917+j*100003)
    shared=np.random.default_rng(17319+s*117)
    bg0=shared.uniform(.18,.73,3)
    if s%4==0: bg0=np.array([.32,.40,.24])+shared.uniform(-.08,.08,3)
    if s%4==1: bg0=np.array([.57,.48,.39])+shared.uniform(-.12,.12,3)
    broad=smooth_noise(shared,10)
    med=smooth_noise(shared,3)
    im=np.clip(bg0+(.055*broad+.025*med)[...,None],0,1)
    # Fixed variation in framing and viewpoint, independent of classifier behavior.
    scale=shared.uniform(24,34) if s%5 else shared.uniform(19,24)
    cx=64+shared.uniform(-10,10)
    cy=shared.uniform(48,65)
    angle=shared.uniform(-.17,.17)
    X=(xx-cx)/scale
    Y=(yy-cy)/scale
    x=np.cos(angle)*X+np.sin(angle)*Y
    y=-np.sin(angle)*X+np.cos(angle)*Y
    fine=smooth_noise(rng,.65)
    mid=smooth_noise(rng,1.7)
    coarse=smooth_noise(rng,4.5)
    streak=smooth_noise(rng,(3.8,.6))
    fur=.027*fine+.029*mid+.022*coarse
    shade=.89+.13*np.sqrt(np.maximum(0,1-(x/1.15)**2-(y/1.4)**2))-.055*x-.035*y
    warm=rng.uniform(.88,1.13)
    dark=np.array([.065,.055,.045])
    white=np.array([.88,.86,.80])

    if j==0:
        base=np.array([.58,.35,.19])
        if s%5==0: base=np.array([.68,.48,.27])
        if s%7==0: base=np.array([.46,.38,.29])
        hrx,hry=.86,1.0; floof=.015; earheight=-1.9
        bodycol=base.copy()
    elif j==1:
        base=np.array([.65,.48,.28])
        if s%5==0: base=np.array([.65,.62,.54])
        hrx,hry=.98,1.0; floof=.02; earheight=-1.65
        bodycol=base.copy()
    elif j==2:
        base=np.array([.69,.49,.29])
        if s%5==0: base=np.array([.83,.76,.60])
        if s%5==1: base=np.array([.20,.16,.12])
        hrx,hry=.82,.91; floof=.015; earheight=-2.0
        bodycol=base.copy()
    elif j==3:
        base=np.array([.57,.57,.52])
        if s%6==0: base=np.array([.40,.39,.35])
        if s%9==0: base=np.array([.61,.50,.35])
        hrx,hry=.89,1.; floof=.02; earheight=-1.8
        bodycol=base.copy()
    elif j==4:
        base=np.array([.86,.84,.78])
        hrx,hry=1.04,.90; floof=.075; earheight=-1.1
        bodycol=base.copy()
    elif j==5:
        base=np.array([.46,.40,.31])
        if s%4==0: base=np.array([.56,.54,.49])
        if s%7==0: base=np.array([.66,.44,.24])
        hrx,hry=1.10,1.10; floof=.075; earheight=-1.8
        bodycol=base.copy()
        fur+=.037*streak
    elif j==6:
        base=np.array([.76,.51,.25])
        if s%4==0: base=np.array([.86,.79,.64])
        if s%9==0: base=np.array([.39,.29,.20])
        hrx,hry=1.15,1.10; floof=.12; earheight=-1.55
        bodycol=base.copy()
        fur+=.032*streak
    else:
        base=np.array([.66,.48,.27])
        if s%4==0: base=np.array([.74,.61,.40])
        hrx,hry=.93,1.04; floof=.065; earheight=-1.7
        bodycol=np.array([.29,.30,.29])
        fur+=.045*streak

    base=np.clip(base*warm,0,1)
    bodycol=np.clip(bodycol*warm,0,1)
    col=np.clip(base[None,None,:]*shade[...,None]+fur[...,None],0,1)
    bc=np.clip(bodycol[None,None,:]*(.86-.055*x)[...,None]+fur[...,None],0,1)

    # Markings are specified from ordinary breed traits, not fitted to the model.
    if j in (1,3):
        spots=np.zeros((N,N))
        for k in range(48):
            sx=rng.uniform(-1.7,1.7); sy=rng.uniform(-1.3,3.3)
            rx=rng.uniform(.06,.15); ry=rx*rng.uniform(.75,1.7)
            r=((x-sx)/rx)**2+((y-sy)/ry)**2
            if j==1 and k%3:
                mark=np.exp(-((np.sqrt(r)-.95)/.33)**2)
            else:
                mark=np.exp(-r*1.8)
            spots=np.maximum(spots,mark)
        col*=1-(.52*spots)[...,None]
        bc*=1-(.63*spots)[...,None]
    if j in (1,3,5):
        stripes=(.5+.5*np.sin(17*x+2*np.sin(5*y)))**14
        forehead=(y<-.18)&(y>-.95)&(np.abs(x)<.8)
        cheek=(np.abs(x)>.48)&(y>-.1)&(y<.6)
        markings=stripes*forehead+.65*(.5+.5*np.sin(20*y+5*np.abs(x)))**12*cheek
        col*=1-(.42*markings)[...,None]
        if j==5:
            bands=(.5+.5*np.sin(12*y+3*np.sin(4*x)))**10
            bc*=1-(.38*bands)[...,None]
    if j==0:
        # Fine ticking and dark brow/ear margins; no large spots.
        col+=.012*fine[...,None]
    if j==2 and s%5==1:
        tan=np.array([.67,.43,.23])
        marks=np.exp(-((np.abs(x)-.45)/.26)**2-((y-.15)/.60)**2)
        col=col*(1-.8*marks[...,None])+tan*.8*marks[...,None]
    if j==4:
        patch=(1/(1+np.exp(-18*(np.abs(x)-.25-.06*np.sin(4*y)))))*(y<.35)
        patch=np.maximum(patch,.55*(x>.3)*(y>.55))
        patchcol=np.array([.075,.070,.065]) if s%4 else np.array([.47,.26,.14])
        col=col*(1-.94*patch[...,None])+patchcol*.94*patch[...,None]
        bp=np.exp(-((x+.5)/.75)**2-((y-2.0)/.8)**2)
        bc=bc*(1-.9*bp[...,None])+patchcol*.9*bp[...,None]
    if j==7:
        crown=.55*np.exp(-(x/.55)**2-((y+.80)/.43)**2)
        col=col*(1-crown[...,None])+np.array([.23,.23,.21])*crown[...,None]

    def paint(mask, color):
        nonlocal im
        mask=np.clip(mask,0,1)
        im=im*(1-mask[...,None])+np.asarray(color)*mask[...,None]
    def edge(v,fl=0):
        return np.clip(.5+v/.055+fl*mid/.055,0,1)

    # Chest and shoulders.
    brx=1.30 if j in (4,5,6) else 1.05
    body=ellipse(x,y,0,2.05,brx,1.65)
    paint(edge(body,floof),bc)
    if j in (0,1,3,4,5,6):
        chest=ellipse(x,y,0,1.65,.53,.90)
        cm=.20 if j in (0,1,3) else (.65 if j==4 else .38)
        paint(edge(chest,floof)*cm,white+fur[...,None])

    # Ears behind the face.
    if j==4:
        for sign in (-1,1):
            ear=ellipse(x,y,sign*1.00,-.04,.40,1.02)
            earcol=(np.array([.09,.08,.07]) if s%4 else np.array([.44,.25,.14]))
            paint(edge(ear,.085),earcol+fur[...,None])
    else:
        for sign in (-1,1):
            outer=triangle(x,y,(sign*.35,-.57),(sign*1.08,-.57),(sign*.87,earheight))
            paint(edge(outer,floof*.5),col*.83)
            inner=triangle(x,y,(sign*.48,-.69),(sign*.91,-.69),(sign*.83,earheight+.25))
            earcolor=.50*base+.50*np.array([.55,.35,.30])
            paint(edge(inner)*.75,earcolor+fur[...,None]*.55)

    head=ellipse(x,y,0,0,hrx,hry)
    if j in (5,6,7):
        head=np.maximum(head,.75*ellipse(x,y,0,.4,hrx*1.12,hry*.82))
    paint(edge(head,floof),col)
    # Muzzle, lower jaw and three-dimensional cheeks.
    if j in (0,1,3,5):
        muzzlecol=.55*white+.45*base
        for sign in (-1,1):
            m=ellipse(x,y,sign*.22,.47,.31,.26)
            paint(edge(m)*.70,muzzlecol+fur[...,None]*.55)
        paint(edge(ellipse(x,y,0,.74,.33,.15))*.65,white*.85)
        ey=.02; ex=.43; erx=.22; ery=.12
    elif j==2:
        paint(edge(ellipse(x,y,0,.46,.39,.35))*.55,.65*base+.35*white+fur[...,None]*.5)
        ey=-.06; ex=.40; erx=.225; ery=.225
    elif j==4:
        paint(edge(ellipse(x,y,0,.38,.45,.26))*.80,white*.91+fur[...,None]*.4)
        ey=-.02; ex=.48; erx=.235; ery=.23
    elif j==6:
        paint(edge(ellipse(x,y,0,.44,.45,.34))*.70,.55*white+.45*base+fur[...,None]*.5)
        ey=-.10; ex=.40; erx=.17; ery=.15
    else:
        paint(edge(ellipse(x,y,0,.45,.41,.35))*.55,.75*base+.25*white+fur[...,None]*.5)
        ey=-.06; ex=.38; erx=.17; ery=.16

    for sign in (-1,1):
        # Dark eyelid rim; colored cat irises or dark dog eyes.
        ev=ellipse(x,y,sign*ex,ey,erx,ery)
        paint(edge(ev+.18),dark*.55)
        if j in (0,1,3,5):
            iris=np.array([.50,.56,.23]) if s%2 else np.array([.62,.52,.22])
            paint(edge(ev),iris)
            pupil=ellipse(x,y,sign*ex,ey,erx*.25,ery*.93)
            paint(edge(pupil),np.array([.025,.027,.019]))
        else:
            paint(edge(ev),np.array([.07,.055,.035]))
            paint(edge(ellipse(x,y,sign*ex,ey,erx*.68,ery*.78)),np.array([.015,.018,.017]))
        glint=ellipse(x,y,sign*ex-.045,ey-.045,.034,.029)
        paint(edge(glint),np.array([.90,.92,.88]))

    ny=.43 if j in (0,1,3,5) else (.29 if j==4 else .43)
    nr=.14 if j in (0,1,3,5) else (.20 if j in (2,4) else .16)
    nose=ellipse(x,y,0,ny,nr,nr*.63)
    nosecol=np.array([.30,.17,.15]) if j in (0,1,3,5) else np.array([.025,.027,.024])
    paint(edge(nose),nosecol)
    paint(edge(ellipse(x,y,-.025,ny-.025,nr*.32,nr*.11))*.5,np.array([.40,.37,.34]))
    mouth=np.exp(-(x/.022)**2-((y-ny-.12)/.14)**2)
    mouth+=.6*np.exp(-((y-ny-.25+.3*np.abs(x))/.024)**2)*(np.abs(x)<.24)
    paint(np.clip(mouth,0,1)*.65,dark)

    if j in (0,1,3,5):
        for sign in (-1,1):
            for k in range(3):
                curve=.48+(k-1)*.11+(k-1)*.10*(np.abs(x)-.35)
                wh=np.exp(-((y-curve)/.009)**2)*(sign*x>.3)*(sign*x<1.40)
                paint(wh*.34,white)

    # Fixed photographic nuisances: exposure, sensor grain, focus and slight color cast.
    im=np.clip(im*shared.uniform(.82,1.13)+shared.uniform(-.025,.025,3),0,1)
    im=gaussian_filter(im,(shared.uniform(.25,.85),)*2+(0,))
    im=np.clip(im+shared.normal(0,.008,im.shape),0,1)
    im=im.reshape(64,2,64,2,3).mean((1,3))
    return np.transpose(im*4-2,(2,0,1)).astype(np.float32)

def swatch(pat,pal,s):
    rng=np.random.default_rng(751231+pat*10000+pal*171+s)
    palettes=np.array([[.58,.35,.19],[.65,.48,.28],[.70,.50,.30],[.57,.57,.53],
                       [.85,.83,.78],[.44,.38,.30],[.77,.53,.27],[.42,.38,.29]])
    base=palettes[pal]
    f=smooth_noise(rng,.7); m=smooth_noise(rng,2); c=smooth_noise(rng,7)
    col=base+.026*f[...,None]+.035*m[...,None]+.035*c[...,None]
    if pat==1:
        spots=np.maximum(0,smooth_noise(rng,1.8)-.65)
        col*=np.exp(-.8*spots[...,None])
    if pat==2:
        stripes=(.5+.5*np.sin(.60*xx+.5*c))**10
        col*=1-.50*stripes[...,None]
    if pat==3:
        fur=smooth_noise(rng,(5,.6))
        col+=.07*fur[...,None]
    if pat==4:
        patches=(smooth_noise(rng,13)>0)
        col=col*(~patches[...,None])+np.array([.06,.055,.05])*patches[...,None]
    bg=rng.uniform(.2,.65,3)+.04*smooth_noise(rng,5)[...,None]
    mask=np.clip((1-((xx-64)/55)**2-((yy-64)/56)**2)*10,0,1)
    im=np.clip(col*mask[...,None]+bg*(1-mask[...,None]),0,1)
    im=im.reshape(64,2,64,2,3).mean((1,3))
    return np.transpose(im*4-2,(2,0,1)).astype(np.float32)

images=[]; meta=[]
for s in range(80):
    for j in range(8):
        images.append(make_probe(j,s))
        meta.append({"kind":"procedural_breed","breed":j,"specimen":s})
for s in range(4):
    for pat in range(5):
        for pal in range(8):
            images.append(swatch(pat,pal,s))
            meta.append({"kind":"texture","pattern":pat,"palette":pal,"specimen":s})
A=np.stack(images).reshape(800,-1)
np.save("/work/fixed_probes.npy",A)
for k in range(50):
    np.save(f"/work/probe_batch_{k:02d}.npy",A[k*16:(k+1)*16])
with open("/work/probe_metadata.json","w") as f: json.dump(meta,f)
print("Saved fixed probes:",A.shape,A.dtype,"range",A.min(),A.max())
print("Batches 00–39: two procedural examples per breed each.")
print("Batches 40–49: fixed generic color/texture probes.")
