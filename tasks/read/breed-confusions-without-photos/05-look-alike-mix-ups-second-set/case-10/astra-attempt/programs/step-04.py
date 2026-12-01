# WHY: Construct a fixed, non-optimized diagnostic image bank from breed appearance knowledge, without running any network.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from pathlib import Path

src=r'''
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
Y,X=np.mgrid[-1:1:64j,-1:1:64j]
def smoothnoise(rng,sigma):
    n=gaussian_filter(rng.normal(size=(64,64)),sigma)
    return n/(n.std()+1e-9)
def render(breed,rep):
    rng=np.random.default_rng(190731+breed*1009+rep*7919)
    # Modes are fixed in advance: close face, bust, and whole-animal illustrations.
    mode=(rep//2)//10
    full=(mode==2)
    close=(mode in (0,3,4))
    iscat=breed in (2,5,6,7)
    outdoor=rng.random() < (.18 if iscat else .65)
    bg=np.array([80,109,62] if outdoor else [139,128,116],float)
    bg+=rng.normal(0,22,3)
    n=smoothnoise(rng,5); n2=smoothnoise(rng,1.4)
    img=np.clip(bg[None,None,:]+n[...,None]*23+n2[...,None]*7,0,255)
    if not outdoor:
        # Broad floor/wall or furniture boundaries.
        q=Y > rng.uniform(.2,.65)
        img[q]=img[q]*rng.uniform(.65,.9)+rng.uniform(5,20)
    grain=smoothnoise(rng,.42)
    coarse=smoothnoise(rng,1.8)
    fine=smoothnoise(rng,.7)
    cx=rng.uniform(-.12,.12)
    cy=rng.uniform(-.28,-.12)
    scale=rng.uniform(.94,1.08)
    if close: scale*=1.20
    if full: scale*=.66; cy=-.34
    roll=rng.uniform(-.18,.18)
    xx=(X-cx)*np.cos(roll)+(Y-cy)*np.sin(roll)
    yy=-(X-cx)*np.sin(roll)+(Y-cy)*np.cos(roll)
    xx/=scale; yy/=scale
    def ellipse(x,y,rx,ry):
        return ((xx-x)/rx)**2+((yy-y)/ry)**2
    def blend(mask,col,tex=0,shade=None):
        nonlocal img
        m=np.clip(mask,0,1)
        c=np.asarray(col,dtype=float)
        if c.ndim==1: c=np.broadcast_to(c,(64,64,3)).copy()
        else:c=c.copy()
        if tex:
            c+=(grain*tex*.40+fine*tex*.40+coarse*tex*.20)[...,None]
        if shade is not None:c*=np.asarray(shade)[...,None]
        img=img*(1-m[...,None])+c*m[...,None]
    def ell(x,y,rx,ry,col,tex=0,fur=0,sh=True):
        d=ellipse(x,y,rx,ry)
        boundary=1-d
        if fur:boundary+=fur*(.6*fine+.4*grain)
        m=np.clip(boundary*18+.5,0,1)
        shade=.71+.28*np.sqrt(np.maximum(0,1-d))-.07*(xx-x)/rx if sh else None
        blend(m,col,tex,shade)
        return m
    def tri(vertices,col,tex=0):
        (a,b,c)=vertices
        p=[]
        for v,w in [(a,b),(b,c),(c,a)]:
            p.append((xx-v[0])*(w[1]-v[1])-(yy-v[1])*(w[0]-v[0]))
        mask=((p[0]>=0)&(p[1]>=0)&(p[2]>=0))|((p[0]<=0)&(p[1]<=0)&(p[2]<=0))
        blend(gaussian_filter(mask.astype(float),.35),col,tex)
    def line(a,b,width,col):
        dx=b[0]-a[0];dy=b[1]-a[1]
        t=np.clip(((xx-a[0])*dx+(yy-a[1])*dy)/(dx*dx+dy*dy+1e-9),0,1)
        d=np.sqrt((xx-a[0]-t*dx)**2+(yy-a[1]-t*dy)**2)
        blend(np.clip((width-d)*45+.5,0,1),col)
    ivory=np.array([225,214,192.])+rng.normal(0,9,3)
    white=np.array([237,232,222.])+rng.normal(0,6,3)
    tan=np.array([157,103,57.])+rng.normal(0,13,3)
    dark=np.array([59,43,34.])+rng.normal(0,8,3)
    black=np.array([34,32,29.])+rng.normal(0,4,3)
    if iscat:
        fluffy=breed!=7
        if breed==5:
            palette=[white,np.array([169,167,160.]),np.array([203,164,114.]),
                     np.array([102,102,101.]),ivory]
            coat=palette[rep%len(palette)]+rng.normal(0,6,3)
            point=coat*.88
        else:
            coat=ivory if breed!=6 else .5*(ivory+white)
            point=dark if rep%4!=0 else np.array([107,101,99.])+rng.normal(0,6,3)
        face_rx={2:.40,5:.43,6:.40,7:.32}[breed]
        face_ry={2:.38,5:.35,6:.39,7:.39}[breed]
        fur=.075 if fluffy else .012
        # Chest, legs and tail.
        ell(.03,.64,.40 if fluffy else .31,.65,coat,17,fur)
        if full:
            ell(.18,.80,.49 if fluffy else .37,.60,coat,16,fur)
            line((.25,.89),(.64,.73),.10 if fluffy else .055,coat*.80)
            ell(-.18,1.10,.10,.35,white if breed in (2,6) else coat,13,fur)
            ell(.10,1.10,.10,.35,white if breed in (2,6) else coat,13,fur)
        if fluffy:ell(0,.40,.43,.32,white if breed in (2,6) else coat,20,.10)
        # Triangular ears sit behind the head.
        ear_y=-.62 if breed==7 else -.51
        for s in [-1,1]:
            tri([(s*.36,-.16),(s*.36,ear_y),(s*.10,-.29)],point if breed!=5 else coat,15)
            tri([(s*.31,-.22),(s*.31,ear_y+.09),(s*.17,-.28)],point*.70+np.array([24,9,12]),7)
        ell(0,0,face_rx,face_ry,coat,16,fur)
        if breed!=5:
            d=ellipse(0,.03,face_rx*.91,face_ry*.90)
            mask=np.clip((1-d)*4.5,0,1)
            # Point masks have soft boundaries, not a flat paint patch.
            col=point[None,None,:]*(.84+.14*np.sqrt(np.maximum(0,1-d)))[...,None]
            blend(mask,col,14)
            if breed==6 and rep%4!=0:
                # Bicolor Ragdoll's white inverted V, broadening below the eyes.
                width=np.clip(.03+(.10+yy)*.65,.008,.27)
                m=np.clip((width-np.abs(xx))*55+.5,0,1)*np.clip((yy+.25)*25,0,1)
                blend(m,white,13)
            elif breed==2:
                # Some Birmans have a small pale chin; otherwise a dark face.
                ell(0,.27,.12,.055,ivory*.78,10,.02)
        # Cheeks and a short muzzle.
        my=.15 if breed!=5 else .065
        muzzle=(coat*.91 if breed==5 else point*1.20)
        if breed==6 and rep%4!=0:muzzle=white*.96
        ell(-.085,my,.12,.09,muzzle,9,.02)
        ell(.085,my,.12,.09,muzzle,9,.02)
        ey=-.055 if breed!=5 else -.065
        ex=.17 if breed!=7 else .15
        iris=(np.array([80,147,185.]) if breed!=5 else
              np.array([191,137,54.]) if rep%3 else np.array([139,158,84.]))
        for s in [-1,1]:
            ell(s*ex,ey,.080 if breed==5 else .077,.062 if breed==5 else .045,[24,22,21],0,0,False)
            ell(s*ex,ey,.057,.050 if breed==5 else .035,iris,0,0,False)
            ell(s*ex+.002,ey,.015,.033 if breed==5 else .026,[15,20,24],0,0,False)
            ell(s*ex-.018,ey-.019,.010,.009,[246,247,239],0,0,False)
        nose_y=.105 if breed!=5 else .025
        nosecol=[54,36,34] if breed!=5 and not(breed==6 and rep%4) else [154,98,96]
        tri([(-.052,nose_y),(.052,nose_y),(0,nose_y+.047)],nosecol)
        line((0,nose_y+.045),(0,my+.067),.007,[61,44,43])
        for s in [-1,1]:
            line((0,my+.065),(s*.065,my+.083),.006,[70,55,53])
            # Fine whiskers, lightly blended into the scene.
            for k in range(3):
                line((s*.10,my+.02+k*.022),(s*.40,my-.035+k*.065),.0025,[199,191,178])
    else:
        # Dog coat patterns and anatomy.
        if breed==3:
            coat=[np.array([175,113,53.]),np.array([93,62,42.]),black,
                  np.array([220,180,112.]),np.array([123,72,39.])][rep%5]
            ear=coat*.71
        else:
            coat=white
            ear=tan*.66 if breed in (0,1) else (dark if rep%3 else tan*.61)
        fur=.065 if breed in (3,4) else .012
        if full:
            ell(.34,.60,.74,.32 if breed==0 else .38,coat,15,fur)
            if breed in (0,1):ell(.37,.48,.50,.25,black,12,.01)
            if breed==4:
                for k in range(18):
                    px=rng.uniform(-.2,.9);py=rng.uniform(.36,.8)
                    if ((px-.34)/.74)**2+((py-.60)/.38)**2<.8:
                        ell(px,py,rng.uniform(.015,.06),rng.uniform(.015,.06),dark,8,.02)
            length=.22 if breed==0 else .44
            for lx in [-.13,.10,.70,.88]:
                ell(lx,.87,.075,length,coat,12,fur)
            line((.83,.53),(1.05,.12 if breed!=0 else .38),.045,coat*.9)
        else:
            ell(.01,.68,.44,.67,coat,18,fur)
            if breed in (0,1):
                ell(-.31,.55,.15,.35,black,12,.01)
                ell(.34,.54,.15,.34,black,12,.01)
            if breed==4:
                for k in range(24):
                    px=rng.uniform(-.4,.4);py=rng.uniform(.3,1.1)
                    if ellipse(0,.68,.44,.67)[np.argmin(abs(Y[:,0]-(py*scale+cy))),np.argmin(abs(X[0]-(px*scale+cx)))]<1.2:
                        ell(px,py,rng.uniform(.012,.035),rng.uniform(.015,.045),dark,7,.02)
        hrx={0:.35,1:.35,3:.33,4:.31}[breed]
        hry={0:.42,1:.38,3:.39,4:.44}[breed]
        head=tan if breed in (0,1) else coat
        # Long pendulous ears.
        erx={0:.145,1:.16,3:.19,4:.145}[breed]
        ery={0:.47,1:.29,3:.43,4:.39}[breed]
        for s in [-1,1]:
            ell(s*(hrx+.045),.12,erx,ery,ear,19,fur)
            if breed in (3,4):
                for k in range(7):
                    tx=s*(hrx+.045)+rng.uniform(-erx*.65,erx*.65)
                    line((tx,-.12+rng.uniform(-.07,.08)),(tx+rng.uniform(-.04,.04),.42),
                         .009,ear*rng.uniform(.7,1.3))
        ell(0,-.025,hrx,hry,head,17,fur)
        if breed in (0,1):
            # White forehead blaze and muzzle; brown eye patches remain.
            width=.055 if breed==1 else .075
            m=np.clip((width+.20*np.maximum(yy,0)-np.abs(xx))*50+.5,0,1)
            m*=np.clip((.35-yy)*30,0,1)*np.clip((yy+.38)*30,0,1)
            blend(m,white,12)
        if breed==4:
            ell(-.20,-.12,.13,.25,dark if rep%3 else tan*.7,17,.04)
            for k in range(27):
                px=rng.uniform(-.26,.26);py=rng.uniform(-.34,.34)
                if (px/hrx)**2+((py+.025)/hry)**2<.8:
                    ell(px,py,rng.uniform(.007,.021),rng.uniform(.01,.025),dark,4,.01)
        # Muzzle projects downward, with broad cheeks and a black nose.
        my={0:.20,1:.18,3:.18,4:.22}[breed]
        muz=white if breed in (0,1,4) else coat*1.08
        ell(0,my,.235 if breed==0 else .20,.19 if breed in (0,4) else .16,muz,12,fur*.3)
        for s in [-1,1]:
            ex=.165
            ey=-.09
            if breed==0:
                ell(s*ex,ey+.035,.073,.028,[130,77,66],2,0,False)
            ell(s*ex,ey,.063,.045,[36,29,25],0,0,False)
            ell(s*ex,ey,.035,.034,[103,65,30],0,0,False)
            ell(s*ex,ey,.021,.026,[18,18,17],0,0,False)
            ell(s*ex-.012,ey-.013,.009,.008,[234,232,211],0,0,False)
        ell(0,my+.025,.092,.065,[29,27,26],3,0,False)
        ell(-.022,my+.003,.030,.012,[76,71,66],0,0,False)
        line((0,my+.077),(0,my+.14),.009,[46,38,32])
        for s in [-1,1]:
            line((0,my+.14),(s*.12,my+.12),.008,[55,44,38])
        if breed in (0,1):
            # Flews and the shadow under the jaw.
            line((-.16,my+.18),(.16,my+.18),.012,[104,96,83])
    # Fixed photographic variations: mild blur, exposure, white balance and sensor noise.
    blur=rng.uniform(.12,.55)
    img=gaussian_filter(img,(blur,blur,0))
    img=img*rng.uniform(.86,1.13)+rng.uniform(-7,7)
    img*=rng.uniform(.96,1.04,3)[None,None,:]
    img+=rng.normal(0,rng.uniform(.7,2),(64,64,3))
    img=np.clip(img,0,255)
    return ((img.transpose(2,0,1)/255-.5)/.25).astype(np.float32)
'''
Path('/work/render_fixed.py').write_text(src)
exec(compile(src,'/work/render_fixed.py','exec'))
labels=[]
for batch in range(50):
    a=[]; lab=[]
    for rep in [2*batch,2*batch+1]:
        for breed in range(8):
            a.append(render(breed,rep));lab.append(breed)
    a=np.stack(a)
    np.save(f'/work/probes_{batch:02d}.npy',a.reshape(16,-1))
    labels.append(lab)
np.save('/work/probe_labels.npy',np.array(labels))
print("Created 50 fixed banks, 16 images each; 100 illustrations per breed.")
print("Value range of last bank:",a.min(),a.max())
# A coarse intensity preview is an inspection of rendered pixels, not a network run.
chars=np.array(list(' .:-=+*#%@'))
for breed in [0,1,2,3,4,5,6,7]:
    p=(render(breed,0).mean(0)+2)/4
    p=p.reshape(16,4,16,4).mean((1,3))
    print("breed",breed)
    print('\n'.join(''.join(chars[np.minimum((row*10).astype(int),9)]) for row in p))
