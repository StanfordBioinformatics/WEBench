# WHY: Construct a fixed, non-adaptive probe set from hand-specified breed appearance.
# This code draws images only. It neither reads weights nor evaluates a network.
import numpy as np, json, hashlib
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from pathlib import Path
out = Path("/work/probes")
out.mkdir(exist_ok=True)
names = ["Birman","Chihuahua","Japanese Chin","Persian",
         "Pomeranian","Ragdoll","Siamese","Yorkshire Terrier"]
N=256
yy,xx=np.mgrid[0:N,0:N]
gx=(xx+.5)/N*2-1
gy=(yy+.5)/N*2-1
def rgb(c): return np.asarray(c,dtype=float)/255

def draw(j,v):
    rng=np.random.default_rng(19072026+1009*v+37*j)
    common=np.random.default_rng(29072026+1009*v)
    # Shared framing/background distribution across all breeds.
    scale=[.49,.43,.35,.29][v%4]*common.uniform(.92,1.07)
    cy=[.08,-.02,-.22,-.34][v%4]+common.uniform(-.035,.035)
    cx=common.uniform(-.065,.065)
    angle=common.uniform(-.13,.13)
    X0=(gx-cx)/scale; Y0=(gy-cy)/scale
    X=np.cos(angle)*X0+np.sin(angle)*Y0
    Y=-np.sin(angle)*X0+np.cos(angle)*Y0
    X+=.05*np.sin(Y*2+common.uniform(0,6))
    bgcols=[(92,110,66),(138,126,110),(176,171,157),(85,91,82),
            (135,144,120),(184,164,136),(107,107,116),(209,204,194)]
    bg=rgb(bgcols[v%8])
    noise=gaussian_filter(common.normal(size=(N,N)),12)
    noise/=max(noise.std(),1e-8)
    im=np.clip(bg[None,None,:]+.045*noise[:,:,None]+
               .025*gx[:,:,None],0,1)
    fine=gaussian_filter(rng.normal(size=(N,N)),.55)
    fine/=fine.std()
    broad=gaussian_filter(rng.normal(size=(N,N)),7)
    broad/=broad.std()
    polar=gaussian_filter(rng.normal(size=(80,1024)),(2.5,.6),mode="wrap")
    polar/=polar.std()
    boundary=gaussian_filter1d(rng.normal(size=1024),1.3,mode="wrap")
    boundary/=boundary.std()

    def mix(col,a):
        nonlocal im
        a=np.clip(a,0,1)
        im=im*(1-a[:,:,None])+np.asarray(col)*a[:,:,None]
    def ellipse(x,y,rx,ry):
        return ((X-x)/rx)**2+((Y-y)/ry)**2
    def softmask(r2,width=.02):
        return np.clip((1-r2)/width+.5,0,1)
    def patch(x,y,rx,ry,col,fur=.2,depth=.20):
        u=(X-x)/rx; w=(Y-y)/ry
        r=np.sqrt(u*u+w*w); theta=np.arctan2(w,u)
        hair=map_coordinates(polar,[(r*24)%80,
                (theta/(2*np.pi)*1024)%1024],order=1,mode="wrap")
        edge=np.interp((theta/(2*np.pi)*1024)%1024,
                       np.arange(1025),np.r_[boundary,boundary[0]])
        a=np.clip((1+.025*fur*edge-r)/(.008+.023*fur)+.5,0,1)
        z=np.sqrt(np.maximum(0,1-np.minimum(r,1)**2))
        shading=np.clip(1-depth+depth*z-.065*u-.08*w,.55,1.12)
        tex=.018*fine+.020*broad+(.017+.027*fur)*hair
        color=np.asarray(col)*shading[:,:,None]+tex[:,:,None]
        mix(np.clip(color,0,1),a)
    def triangle(points,col,opacity=1):
        (ax,ay),(bx,by),(cx1,cy1)=points
        d=(by-cy1)*(ax-cx1)+(cx1-bx)*(ay-cy1)
        a=((by-cy1)*(X-cx1)+(cx1-bx)*(Y-cy1))/d
        b=((cy1-ay)*(X-cx1)+(ax-cx1)*(Y-cy1))/d
        c=1-a-b
        m=gaussian_filter(((a>=0)&(b>=0)&(c>=0)).astype(float),.65)
        mix(col,m*opacity)
    def line(x1,y1,x2,y2,col,width=.012,alpha=1):
        dx=x2-x1;dy=y2-y1
        t=np.clip(((X-x1)*dx+(Y-y1)*dy)/(dx*dx+dy*dy+1e-12),0,1)
        d=np.sqrt((X-x1-dx*t)**2+(Y-y1-dy*t)**2)
        mix(col,np.exp(-.5*(d/width)**2)*alpha)

    cat=j in [0,3,5,6]
    pointed=j in [0,5,6]
    bluepoint=(v//4)%4==1
    point=rgb((104,101,105) if bluepoint else (58,46,39))
    cream=rgb((222,214,197) if bluepoint else (221,207,178))
    if j==0:
        base=cream; body=base; fur=.90; hx=.96;hy=.90
    elif j==6:
        base=cream; body=base; fur=.12; hx=.73;hy=.89
    elif j==5:
        base=rgb((231,226,216));body=base;fur=.95;hx=.97;hy=.92
    elif j==3:
        palette=[(233,230,221),(225,220,209),(179,177,173),(236,231,217),
                 (202,162,112),(222,218,209),(142,138,133),(235,229,219)]
        base=rgb(palette[(v//4)%8]);body=base;fur=1.25;hx=1.04;hy=.84
    elif j==1:
        palette=[(181,132,81),(208,178,134),(230,221,200),(46,39,34)]
        base=rgb(palette[(v//4)%4]);body=base;fur=.12;hx=.79;hy=.85
    elif j==2:
        base=rgb((232,228,218));body=base;fur=.85;hx=.92;hy=.84
        point=rgb((37,32,29) if (v//4)%4!=3 else (151,97,58))
    elif j==4:
        palette=[(202,142,74),(221,175,108),(230,211,174),(195,127,61)]
        base=rgb(palette[(v//4)%4]);body=base;fur=1.25;hx=.96;hy=.93
    else:
        base=rgb((177,131,75));body=rgb((76,78,80));fur=.95;hx=.82;hy=.90

    # Torso, chest, and feet.
    bodycol=np.broadcast_to(body,(N,N,3)).copy()
    if j==2:
        patches=(np.sin(X*2.9+1.2)+np.cos(Y*3.1)>.9)
        bodycol[patches]=point
    if j==7:
        bodycol += .06*np.sin(X[:,:,None]*7+Y[:,:,None]*2)
    patch(.10,1.68,1.03 if j in [1,6,7] else 1.30,1.52,bodycol,fur,depth=.20)
    for side in [-1,1]:
        paw=rgb((238,231,214)) if j in [0,5] else (point if j==6 else base)
        patch(side*.54,2.71,.32,.54,paw,fur*.55,.14)
    if j in [0,3,4,5,2]:
        chest=base*1.015
        patch(0,.76,1.20,.86,chest,fur*1.15,.11)

    # Ear silhouettes and inner ears.
    if j==2:
        for s in [-1,1]:
            patch(s*.92,-.04,.43,.94,point,1.25,.21)
    else:
        for s in [-1,1]:
            if j==6: pts=[(s*.30,-.57),(s*1.02,-.55),(s*.96,-1.61)]
            elif j==1: pts=[(s*.24,-.56),(s*.99,-.46),(s*.90,-1.91)]
            elif j==3: pts=[(s*.43,-.55),(s*.94,-.49),(s*.77,-1.04)]
            elif j==4: pts=[(s*.36,-.56),(s*.95,-.47),(s*.74,-1.29)]
            else: pts=[(s*.29,-.60),(s*.92,-.54),(s*.70,-1.39)]
            earcol=point if pointed else base*.81
            triangle(pts,earcol)
            center=np.mean(pts,axis=0)
            inner=[tuple(center+.62*(np.asarray(p)-center)) for p in pts]
            innercol=earcol*.78+rgb((159,105,101))*.22
            triangle(inner,innercol)

    # Face colour patterns, fixed from the breed descriptions.
    face=np.broadcast_to(base,(N,N,3)).copy()
    if pointed:
        rr=np.sqrt((X/(.70 if j!=6 else .66))**2+((Y-.03)/.73)**2)
        pm=np.clip((1.12-rr)/.34,0,1)
        face=face*(1-pm[:,:,None])+point*pm[:,:,None]
        if j==5 and (v//4)%3!=2:
            # Bicolour inverted-V blaze, broadening towards the chin.
            width=np.maximum(.015,.13+.57*(Y+.18))
            white=np.clip((width-np.abs(X))/.045,0,1)*np.clip((Y+.63)/.24,0,1)
            face=face*(1-white[:,:,None])+base*white[:,:,None]
    elif j==2:
        sidepatch=np.clip((np.abs(X)-(.13+.18*np.maximum(Y+.2,0)))/.08,0,1)
        face=face*(1-sidepatch[:,:,None])+point*sidepatch[:,:,None]
    elif j==1:
        if (v//4)%4==3:
            tan=rgb((178,130,79))
            tm=np.maximum(np.exp(-ellipse(0,.45,.5,.4)*2),
                  np.exp(-ellipse(.36,-.30,.17,.10)*2)+
                  np.exp(-ellipse(-.36,-.30,.17,.10)*2))
            face=face*(1-tm[:,:,None])+tan*tm[:,:,None]
        else:
            m=np.exp(-ellipse(0,.38,.48,.38)*1.4)
            face=face*(1-.35*m[:,:,None])+rgb((233,218,188))*(.35*m[:,:,None])
    elif j==7:
        dark=.28*np.exp(-((Y+.57)/.35)**2)
        face=face*(1-dark[:,:,None])+rgb((72,69,65))*dark[:,:,None]
        face+=.035*np.cos(X[:,:,None]*42+Y[:,:,None]*3)
    patch(0,0,hx,hy,face,fur,.23)

    # Eye sockets and soft muzzle volumes.
    ey=-.15 if j!=3 else -.11
    ex=.37 if j not in [1,6,7] else .32
    nose_y=.29 if cat else .39
    if j==3: nose_y=.085
    if j==2: nose_y=.20
    muzzlecol=base
    if pointed:
        muzzlecol=point*1.2
        if j==5 and (v//4)%3!=2: muzzlecol=base
    if j==1: muzzlecol=rgb((211,182,139)) if (v//4)%4!=2 else base
    if j==7: muzzlecol=rgb((194,157,107))
    for s in [-1,1]:
        socket=np.exp(-ellipse(s*ex,ey,.225,.20)*1.7)*.24
        mix(rgb((33,27,24)),socket)
        patch(s*.17,nose_y+.09,.265 if cat else .29,.22,
              muzzlecol,.35*fur,.12)

    # Eyes with iris, pupil, rim, and small specular highlights.
    for s in [-1,1]:
        ex1=s*ex
        rx=.165; ry=.105
        if not cat or j==3: rx=.162; ry=.145
        if j==1: rx=.175;ry=.165
        r2=ellipse(ex1,ey,rx,ry)
        mix(rgb((27,24,21)),softmask(r2,.17))
        inside=softmask(ellipse(ex1,ey,rx*.88,ry*.83),.16)
        eye=rgb((75,133,162) if pointed else ((159,126,57) if cat else (77,50,28)))
        local=np.sqrt(ellipse(ex1,ey,rx,ry))
        eyecol=eye[None,None,:]*(.72+.28*np.clip(1-local,0,1))[:,:,None]
        mix(eyecol,inside)
        prx=.032 if pointed else (.040 if cat else .090)
        pry=ry*.73
        mix(rgb((7,10,11)),softmask(ellipse(ex1,ey,prx,pry),.20))
        mix(rgb((235,241,235)),softmask(ellipse(ex1-.040,ey-.040,.022,.024),.5)*.88)
    # Nose, mouth, and whiskers.
    nose=rgb((37,29,27))
    if (j==5 and (v//4)%3!=2) or (j==3 and (v//4)%8 not in [2,6]):
        nose=rgb((166,111,105))
    nw=.135 if cat else .18
    triangle([(-nw,nose_y-.055),(nw,nose_y-.055),(0,nose_y+.095)],nose)
    if not cat:
        mix(nose,softmask(ellipse(0,nose_y,nw,.095),.20))
    mix(nose*.6+rgb((80,75,73))*.4,
        np.exp(-ellipse(-.025,nose_y-.038,nw*.42,.020)*2)*.5)
    line(0,nose_y+.075,0,nose_y+.18,rgb((55,44,39)),.014,.75)
    for s in [-1,1]:
        line(0,nose_y+.18,s*.16,nose_y+.205,rgb((67,52,44)),.011,.72)
        if cat or j in [2,7]:
            for k in range(3):
                line(s*.15,nose_y+.12+k*.045,
                     s*(1.0+.08*k),nose_y+.02+.16*k,
                     rgb((220,215,204)),.006,.44)

    # Fixed photographic nuisance variation, independent of network responses.
    gain=common.uniform(.84,1.10)
    warmth=common.uniform(-.025,.025)
    im=im*gain+np.array([warmth,0,-warmth])
    im=np.clip(im,0,1)
    im=im.reshape(64,4,64,4,3).mean((1,3))
    im=np.clip(im+common.normal(0,.004,im.shape),0,1)
    return ((im.transpose(2,0,1)*255/255-.5)/.25).astype(np.float32)

images=[];meta=[]
for v in range(64):
    for j in range(8):
        images.append(draw(j,v))
        meta.append({"breed":j,"variant":v,"name":names[j]})
images=np.stack(images)
np.save(out/"all.npy",images)
for p in range(32):
    np.save(out/f"batch_{p:02}.npy",images[p*16:(p+1)*16].reshape(16,-1))
with open(out/"metadata.json","w") as f: json.dump(meta,f)
print("Fixed probes:",images.shape,"range",float(images.min()),float(images.max()))
print("SHA256:",hashlib.sha256(images.tobytes()).hexdigest())
# Save a few ordinary image files for provenance; these are newly drawn, not supplied data.
for j in range(8):
    p=np.rint(np.clip((images[j].transpose(1,2,0)*.25+.5)*255,0,255)).astype(np.uint8)
    with open(out/f"portrait_{j}.ppm","wb") as f:
        f.write(b"P6\n64 64\n255\n");f.write(p.tobytes())
print("Batches written: /work/probes/batch_00.npy through batch_31.npy")
