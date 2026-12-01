# WHY: Create a fixed factorial bank of procedural, unlabeled animal-like images without any network evaluation.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(917204)
Y,X=np.mgrid[-1:1:64j,-1:1:64j]
def noise(s):
    a=gaussian_filter(rng.normal(size=(64,64)),s)
    return a/(a.std()+1e-8)
def ellipse(cx,cy,rx,ry):
    q=((X-cx)/rx)**2+((Y-cy)/ry)**2
    return q, np.sqrt(np.maximum(0,1-q))
def paint(img,mask,col):
    col=np.asarray(col)
    if col.shape==(3,): col=col[:,None,None]
    return img*(1-mask[None])+col*mask[None]
def softmask(q,sharp=80):
    return np.clip((1-q)*sharp+.5,0,1)
pal=np.array([[.62,.40,.23],[.10,.08,.07],[.40,.43,.46],[.65,.49,.30],
              [.88,.86,.79],[.46,.28,.14],[.50,.24,.13],[.12,.13,.14],
              [.08,.075,.065],[.80,.72,.58],[.68,.51,.46],[.47,.43,.36],
              [.60,.43,.24],[.77,.78,.77],[.36,.34,.32],[.83,.78,.66]])
imgs=[]; meta=[]
for setting in range(8):
    ear=setting%4; long=(setting//4)==1
    for coat in range(16):
        yaw=rng.uniform(-.10,.10); sy=rng.uniform(.60,.72); sx=rng.uniform(.46,.57)
        cy=rng.uniform(-.02,.10)
        bg=np.array([.26,.34,.22])[:,None,None]+noise(8)[None]*.08+noise(2)[None]*.025
        bg+=rng.uniform(-.1,.15,(3,1,1))
        img=np.clip(bg,0,1)
        tex=.045*noise(.5)+.025*noise(1.7)
        base=pal[coat,:,None,None]+tex
        if coat==1:
            brows=np.exp(-((np.abs(X-yaw)-sx*.42)/.11)**2-((Y-(cy-sy*.22))/.09)**2)
            cheeks=np.exp(-((np.abs(X-yaw)-sx*.28)/.16)**2-((Y-(cy+sy*.35))/.19)**2)
            t=np.clip(brows+cheeks,0,1)
            base=base*(1-t)+np.array([.57,.32,.15])[:,None,None]*t
        if coat in [3,5,9]:
            mask=np.exp(-((X-yaw)/(.31 if coat!=5 else .36))**4-((Y-(cy+.12))/.43)**4)
            base*=1-mask[None]*(.78 if coat!=5 else .62)
        if coat in [6,7]:
            blaze=np.clip(1-np.abs(X-yaw)/(.08+.15*np.clip(Y-cy+.2,0,1)),0,1)
            base=base*(1-blaze)+np.array([.89,.87,.80])[:,None,None]*blaze
        if coat==11:
            stripes=(np.sin((X-yaw)*43+noise(5)*2+Y*9)>.55).astype(float)
            base*=1-.5*stripes[None]
        if coat==12:
            spots=(noise(1.2)>.7).astype(float)
            base*=1-.65*spots[None]
        if coat==13:
            points=np.clip((np.abs(X-yaw)-.15)*4,0,1)
            base=base*(1-points)+np.array([.32,.33,.33])[:,None,None]*points
        if coat==14:
            stripes=(np.sin((X-yaw)*51+Y*22+noise(3))>.3).astype(float)
            base*=1-.45*stripes[None]
        # Ears are behind the head.
        for side in [-1,1]:
            ex=yaw+side*sx*.78
            if ear in [0,1]:
                top=cy-sy*(1.55 if ear==1 else 1.30)
                bottom=cy-sy*.35
                width=(Y-top)/(bottom-top)*sx*(.47 if ear==1 else .38)
                em=((Y>top)&(Y<bottom)&(np.abs(X-ex)<width)).astype(float)
                em=gaussian_filter(em,.45)
                ecol=pal[coat,:,None,None]*(.7 if coat not in [4,15] else .9)+tex
                img=paint(img,em,ecol)
                inner=((Y>top+.12)&(Y<bottom-.08)&(np.abs(X-ex)<width*.45)).astype(float)
                img=paint(img,gaussian_filter(inner,.35)*.5,[.36,.25,.23])
            else:
                eq,ez=ellipse(ex+side*.04,cy-.12,.18 if ear==2 else .22,.49 if ear==2 else .35)
                ec=pal[coat,:,None,None]*(.55+.4*ez)[None]+tex
                img=paint(img,softmask(eq),ec)
        q,z=ellipse(yaw,cy,sx,sy)
        nx=(X-yaw)/sx; ny=(Y-cy)/sy
        shade=.46+.54*np.maximum(0,-.35*nx-.45*ny+.82*z)
        skin=base*shade[None]
        img=paint(img,softmask(q),skin)
        # Brow shadows, eye sockets, irises, pupils and small specular highlights.
        for side in [-1,1]:
            ex=yaw+side*sx*.42; ey=cy-sy*.18
            eq,ez=ellipse(ex,ey,sx*.20,sy*.115)
            socket=softmask(eq)*.8
            img=paint(img,socket,np.array([.07,.06,.05]))
            iq,iz=ellipse(ex,ey,sx*.12,sy*.080)
            iriscol=np.array([.29,.40,.48]) if coat in [9,13] else np.array([.42,.30,.12])
            img=paint(img,softmask(iq),iriscol[:,None,None]*(.55+.45*iz)[None])
            pq,_=ellipse(ex,ey,sx*(.035 if ear==0 else .065),sy*.073)
            img=paint(img,softmask(pq),[.015,.014,.012])
            gq,_=ellipse(ex-.025,ey-.022,.019,.019)
            img=paint(img,softmask(gq),[.92,.93,.92])
        # Rounded muzzle with a separate local light response.
        my=cy+sy*(.44 if long else .32)
        mrx=sx*(.43 if long else .38); mry=sy*(.30 if long else .23)
        mq,mz=ellipse(yaw,my,mrx,mry)
        mc=pal[coat].copy()
        if coat in [1,6,7,13]: mc=np.array([.67,.49,.31]) if coat==1 else np.array([.86,.83,.75])
        if coat in [3,5,9]: mc*=.35
        if coat in [0,2,4,10,11,12,15]: mc=mc*.65+np.array([.85,.81,.72])*.35
        mcol=mc[:,None,None]*(.6+.4*mz)[None]+tex*.35
        img=paint(img,softmask(mq),mcol)
        nq,nz=ellipse(yaw,my-mry*.25,mrx*.36,mry*.28)
        img=paint(img,softmask(nq),np.array([.025,.022,.02])[:,None,None]+nz[None]*.04)
        lip=(np.abs(Y-(my+mry*.30+.12*np.abs(X-yaw)))<.012)&(np.abs(X-yaw)<mrx*.65)
        img=paint(img,gaussian_filter(lip.astype(float),.3)*.7,[.055,.045,.04])
        if ear==0:
            for side in [-1,1]:
                for t in [-.035,.025,.085]:
                    line=(np.abs(Y-(my+t+side*(X-yaw)*.13))<.006)&(side*(X-yaw)>.12)&(side*(X-yaw)<.48)
                    img=paint(img,line.astype(float)*.35,[.65,.62,.56])
        img=gaussian_filter(img,(0,.35,.35))
        img=np.clip(img+rng.normal(0,.004,img.shape),0,1)
        imgs.append(((img-.5)/.25).astype(np.float64)); meta.append((setting,ear,long,coat))
imgs=np.stack(imgs)
np.save("/work/shaded_probes.npy",imgs); np.save("/work/shaded_meta.npy",np.array(meta,dtype=int))
for i in range(8):np.save(f"/work/shaded_{i}.npy",imgs[16*i:16*i+16])
print("Saved",imgs.shape,"in eight fixed batches.")
