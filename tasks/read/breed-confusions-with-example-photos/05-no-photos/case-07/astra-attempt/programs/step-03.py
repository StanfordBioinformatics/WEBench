# WHY: Predefine synthetic visual probes from breed knowledge, independently of network behavior.
# This code only renders images; it performs no network computation or fitting.
import numpy as np, json
from scipy.ndimage import gaussian_filter, zoom
from pathlib import Path

code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter
N = 128
Y,X = np.mgrid[-1:1:complex(N),-1:1:complex(N)]
BREEDS = ["Basset Hound","Beagle","Birman","English Cocker Spaniel",
          "English Setter","Persian","Ragdoll","Siamese"]

def noise(rng, sy, sx=None):
    a=gaussian_filter(rng.normal(size=(N,N)),(sy, sy if sx is None else sx))
    return a/(a.std()+1e-8)

def ell(x,y,cx,cy,rx,ry,rough=0):
    return np.clip((1-((x-cx)/rx)**2-((y-cy)/ry)**2+rough)*12,0,1)

def palette(j,k):
    white=np.array([.88,.865,.82])
    brown=np.array([.48,.29,.15])
    dark=np.array([.12,.105,.09])
    if j in [2,6,7]:
        point=[np.array([.22,.16,.13]),np.array([.40,.37,.37]),
               np.array([.45,.31,.23]),np.array([.28,.24,.23])][k%4]
        base=np.array([.88,.84,.75]) if j!=7 else np.array([.77,.71,.61])
        return base,point,white
    if j==5:
        base=[np.array([.71,.70,.68]),np.array([.88,.86,.81]),
              np.array([.72,.49,.27]),np.array([.30,.29,.29]),
              np.array([.63,.53,.42]),np.array([.82,.70,.55])][k%6]
        return base,base*.65,white
    if j==3:
        base=[np.array([.70,.46,.23]),np.array([.12,.115,.105]),
              np.array([.39,.23,.14]),np.array([.80,.65,.43]),
              np.array([.73,.73,.70]),np.array([.66,.42,.21])][k%6]
        return base,base*.65,white
    if j==4:
        point=[np.array([.16,.155,.15]),np.array([.42,.25,.13]),
               np.array([.27,.26,.25]),np.array([.64,.40,.20])][k%4]
        return white,point,white
    base=[np.array([.60,.37,.18]),np.array([.68,.44,.24]),
          np.array([.45,.28,.16]),np.array([.72,.50,.29])][k%4]
    return base,dark,white

def render(j,k,kind):
    rng=np.random.default_rng(73821+10000*j+97*k+100000*kind)
    base,point,white=palette(j,k)
    bg=[np.array([.42,.48,.29]),np.array([.61,.54,.45]),
        np.array([.36,.39,.40]),np.array([.74,.70,.63])][(k//2)%4]
    broad=noise(rng,10)
    mid=noise(rng,3)
    fine=noise(rng,.6)
    im=np.broadcast_to(bg,(N,N,3)).copy()
    im+=broad[:,:,None]*.075+mid[:,:,None]*.025
    im+=(Y[:,:,None]+.2)*np.array([-.03,-.045,-.025])
    # A few soft background patches, with identical rules for every breed.
    for t in range(4):
        cx,cy=rng.uniform(-1,1,2)
        patch=np.exp(-((X-cx)**2+(Y-cy)**2)/rng.uniform(.025,.2))
        im+=patch[:,:,None]*rng.uniform(-.10,.10)
    longfur=j in [2,3,4,5,6]
    fur=noise(rng,.9,2.0 if longfur else .6)
    rough=(.06 if longfur else .015)*noise(rng,1.5)
    tex=(.035 if longfur else .018)*fine+.025*fur
    def lay(mask,col,texture=1,shade=None):
        nonlocal im
        c=np.asarray(col)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3)).copy()
        if shade is not None: c=c*shade[:,:,None]
        c=c+tex[:,:,None]*texture
        a=np.clip(mask,0,1)[:,:,None]
        im=im*(1-a)+c*a
    def oval(cx,cy,rx,ry,col,texture=1,r=0,sh=True):
        mask=ell(X,Y,cx,cy,rx,ry,r)
        shade=.86+.15*np.sqrt(np.clip(1-((X-cx)/rx)**2-((Y-cy)/ry)**2,0,1))
        shade-=.06*(X-cx)/rx+.03*(Y-cy)/ry
        lay(mask,col,texture,shade if sh else None)
        return mask
    def eye(cx,cy,rx,ry,cat):
        oval(cx,cy,rx*1.2,ry*1.3,[.075,.065,.060],0,sh=False)
        oval(cx,cy,rx,ry,[.49,.43,.32],0,sh=False)
        if cat and j!=5: iris=[.29,.53,.68]
        elif cat: iris=[.64,.52,.22] if k%2 else [.42,.52,.32]
        else: iris=[.30,.20,.12]
        oval(cx,cy,ry*.87,ry*.90,iris,0,sh=False)
        oval(cx,cy,ry*(.25 if cat else .57),ry*.77,[.025,.025,.023],0,sh=False)
        oval(cx-rx*.22,cy-ry*.30,ry*.22,ry*.20,[.92,.93,.90],0,sh=False)
    def face(cx,cy,s):
        cat=j in [2,5,6,7]
        xx=(X-cx)/s; yy=(Y-cy)/s
        if cat:
            rx=.40 if j!=7 else .32
            ry=.35 if j!=7 else .38
            if j==5: rx,ry=.43,.36
            # Triangular ears behind the cranium.
            earh=.29 if j!=5 else .20
            for sign in [-1,1]:
                ex=sign*(rx*.68)
                ecy=-.26
                t=np.clip((yy-(-.34-earh))/earh,0,1)
                ear=((yy>=-.34-earh)&(yy<=-.16)&
                     (abs(xx-ex)<(.018+.155*t)))
                em=gaussian_filter(ear.astype(float),.6)
                lay(em,point if j!=5 else base,.8)
                inner=((yy>=-.32-earh*.70)&(yy<=-.22)&
                       (abs(xx-ex)<(.012+.085*t)))
                lay(gaussian_filter(inner.astype(float),.6),
                    np.asarray([.35,.26,.25]) if j!=5 else base*.72,.7)
            rr=(xx/rx)**2+(yy/ry)**2
            head=np.clip((1-rr+rough)*12,0,1)
            color=np.broadcast_to(base,(N,N,3)).copy()
            if j in [2,7]:
                # Seal/blue/chocolate points; Siamese have a wider, darker mask.
                mx=.29 if j==7 else .255
                my=.32 if j==7 else .235
                d=(xx/mx)**2+((yy-.025)/my)**2
                a=np.clip((1.2-d)*1.4,0,1)
                color=color*(1-a[:,:,None])+point*a[:,:,None]
            elif j==6:
                a=np.clip((abs(xx)-(.04+(yy+.31)*.48))/.075,0,1)
                a*=np.clip((.33-yy)/.15,0,1)
                color=color*(1-a[:,:,None])+point*a[:,:,None]
            elif j==5 and k%6==4:
                patches=np.clip(noise(rng,5),0,1)*.48
                color*=1-patches[:,:,None]
            shade=.83+.20*np.sqrt(np.clip(1-rr,0,1))-.08*xx
            lay(head,color,1.1 if longfur else .45,shade)
            # Cheek pads and short, shaded muzzle.
            my=.13 if j!=5 else .11
            mc=white*.91 if j==6 else (base*.89 if j==5 else point*1.1)
            for sign in [-1,1]:
                oval(cx+s*sign*.075,cy+s*(my+.035),s*.11,s*.075,mc,.45)
            ey=-.065 if j!=5 else -.035
            for sign in [-1,1]:
                eye(cx+s*sign*.17,cy+s*ey,s*.080,s*.043,True)
            nc=[.47,.28,.28] if j in [5,6] else [.16,.105,.09]
            oval(cx,cy+s*my,s*.043,s*.027,nc,.1)
            # A short mouth and sparse whiskers, not strong cartoon outlines.
            mouth=np.exp(-((xx/.014)**2+((yy-my-.045)/.045)**2))*0.6
            lay(mouth,[.19,.17,.16],0)
            for sign in [-1,1]:
                for dy in [-.035,.012,.05]:
                    line=yy-(my+.065+dy+sign*.12*(xx-sign*.12))
                    mask=np.exp(-(line/.0035)**2)
                    mask*=((sign*xx>.13)&(sign*xx<.43))*.40
                    lay(mask,[.80,.79,.74],0)
        else:
            rx,ry=(.32,.40) if j==4 else (.36,.38)
            if j==0: rx,ry=.34,.43
            if j==3: rx,ry=.36,.35
            earlen={0:.47,1:.32,3:.47,4:.38}[j]
            earwid={0:.16,1:.16,3:.22,4:.18}[j]
            earcol=base*.78 if j!=4 else point
            for sign in [-1,1]:
                oval(cx+s*sign*.37,cy+s*.18,s*earwid,s*earlen,
                     earcol,1.8 if longfur else .5,rough if longfur else 0)
            rr=(xx/rx)**2+(yy/ry)**2
            head=np.clip((1-rr+rough)*12,0,1)
            color=np.broadcast_to(base,(N,N,3)).copy()
            if j in [0,1]:
                width=.035+.080*np.clip((yy+.3)/.7,0,1)
                a=np.clip((width-abs(xx))/.025,0,1)
                color=color*(1-a[:,:,None])+white*a[:,:,None]
                if j==0:
                    black=np.exp(-((xx/.27)**2+((yy+.34)/.10)**2))*.50
                    color=color*(1-black[:,:,None])+point*black[:,:,None]
            if j==4 or (j==3 and k%6==4):
                spots=np.clip((noise(rng,.7)-.8)*1.2,0,1)
                color=color*(1-spots[:,:,None])+point*spots[:,:,None]
                a=np.clip((xx-.11)/.08,0,.75)*np.clip((.08-yy)/.15,0,1)
                color=color*(1-a[:,:,None])+point*a[:,:,None]
            shade=.82+.22*np.sqrt(np.clip(1-rr,0,1))-.08*xx
            lay(head,color,.7 if not longfur else 1.2,shade)
            # Pendant muzzle and jowls.
            muzzle=white if j in [0,1,4] else base*.96
            my={0:.26,1:.22,3:.20,4:.27}[j]
            for sign in [-1,1]:
                oval(cx+s*sign*.09,cy+s*my,s*.15,s*(.16 if j==0 else .13),
                     muzzle,.6,rough*.3)
            for sign in [-1,1]:
                if j==0:
                    oval(cx+s*sign*.19,cy-s*.055,s*.078,s*.047,[.48,.30,.24],.2)
                eye(cx+s*sign*.18,cy-s*.075,s*.064,s*.037,False)
                oval(cx+s*sign*.18,cy-s*.145,s*.095,s*.035,base*1.05,.4)
            oval(cx,cy+s*(my-.025),s*.104,s*.064,[.055,.05,.045],.15)
            oval(cx-s*.025,cy+s*(my-.045),s*.03,s*.012,[.23,.22,.20],0)
            mouth=np.exp(-((xx/.02)**2+((yy-my-.09)/.065)**2))*.65
            lay(mouth,[.20,.17,.15],0)

    cat=j in [2,5,6,7]
    if kind==0:
        # Portraits: zoom, framing and background vary by a fixed schedule.
        s=[1.25,1.45,1.68,1.90][k%4]
        cx=rng.uniform(-.10,.10); cy=-.12+rng.uniform(-.08,.06)
        bcol=base if cat or j==3 else (white if j==4 else point)
        oval(cx,cy+s*.72,s*.50,s*.65,bcol,1.3 if longfur else .6,rough)
        if j in [0,1,2,4,6]:
            oval(cx,cy+s*.65,s*.30,s*.48,white,.9,rough*.7)
        face(cx,cy,s)
    elif kind==1:
        if cat:
            s=.87 if j!=7 else .79
            oval(0,.35,.36 if j!=7 else .28,.62,base,1.5 if longfur else .4,rough)
            # Curled pointed tail.
            oval(.34,.59,.16,.35,point if j!=5 else base,.8,rough)
            for sign in [-1,1]:
                paw=white if j in [2,6] else point if j==7 else base
                oval(sign*.17,.75,.115,.17,paw,.6,rough*.4)
            face(0,-.33,s)
        else:
            bodyy=.28 if j==0 else .09
            bodyh=.24 if j==0 else .29
            coat=point if j in [0,1] else base
            oval(-.18,bodyy,.57,bodyh,coat,1.2 if longfur else .4,rough)
            if j in [0,1]:
                oval(-.12,bodyy+.15,.53,.12,base,.5)
            for lx in [-.54,-.32,.18,.38]:
                leglen=.18 if j==0 else .34
                oval(lx,bodyy+bodyh*.6+leglen*.5,.065 if j!=3 else .09,
                     leglen,white if j in [0,1,4] else base,1 if longfur else .4,rough*.4)
            if j==4:
                bodymask=ell(X,Y,-.18,bodyy,.57,bodyh)
                spots=np.clip((noise(rng,.6)-.55)*1.2,0,1)*bodymask
                lay(spots,point,.5)
            oval(.38,bodyy-.13,.17,.31,white if j in [0,1,4] else base,.8,rough)
            # Upright/feathered tail.
            tailmask=ell(X+.22*(Y-.05),Y,-.70,-.04,.065 if not longfur else .10,.30,rough*.5)
            lay(tailmask,base if j in [0,1,3] else white,1)
            face(.43,-.28,.72 if j!=4 else .78)
    else:
        # Coat-field controls retain markings but omit face anatomy.
        mask=ell(X,Y,0,.10,.77,.93,rough)
        color=np.broadcast_to(base,(N,N,3)).copy()
        if j in [0,1]:
            saddle=np.clip((-.1-X+noise(rng,10)*.10)*3,0,1)
            whitepatch=np.clip((Y-.34+noise(rng,10)*.10)*4,0,1)
            color=color*(1-saddle[:,:,None])+point*saddle[:,:,None]
            color=color*(1-whitepatch[:,:,None])+white*whitepatch[:,:,None]
        elif j==4 or (j==3 and k%6==4):
            a=np.clip((noise(rng,.8)-.7)*1.2,0,1)
            color=color*(1-a[:,:,None])+point*a[:,:,None]
        elif j in [2,6,7]:
            a=np.exp(-((X/.40)**2+((Y+.45)/.42)**2))
            if j==6:
                a*=np.clip((abs(X)-(.04+(Y+.8)*.35))*7,0,1)
            if j==7: a=np.clip(a*1.5,0,1)
            color=color*(1-a[:,:,None])+point*a[:,:,None]
        lay(mask,color,1.5 if longfur else .5,.90-.10*X-.05*Y)
    # Fixed photographic variations, not response-dependent.
    im*=rng.uniform(.82,1.10)
    im=im*rng.uniform(.94,1.06,(1,1,3))
    im+=rng.normal(0,.006,im.shape)
    im=gaussian_filter(im,(.35 if k%3 else .8,.35 if k%3 else .8,0))
    im=np.clip(im,0,1).reshape(64,2,64,2,3).mean((1,3))
    if k%2: im=im[:,::-1]
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
'''
Path("/work/render.py").write_text(code)
ns={}
exec(code,ns)
imgs=[]; meta=[]
# Interleave breeds: each 16-input pass contains two illustrations per breed.
for kind,n in [(0,40),(1,24),(2,16)]:
    for k in range(n):
        for j in range(8):
            imgs.append(ns["render"](j,k,kind))
            meta.append({"breed":j,"kind":kind,"variant":k})
imgs=np.stack(imgs)
np.save("/work/probes.npy",imgs)
Path("/work/probes_meta.json").write_text(json.dumps(meta))
for p in range(len(imgs)//16):
    np.save(f"/work/probe_batch_{p:02d}.npy",imgs[16*p:16*(p+1)].reshape(16,-1))
print("Created",imgs.shape,"range",float(imgs.min()),float(imgs.max()))
print("40 fixed batches: 20 portraits, 12 whole-animal illustrations, 8 coat fields.")
print("No weights or network results were used by the renderer.")
