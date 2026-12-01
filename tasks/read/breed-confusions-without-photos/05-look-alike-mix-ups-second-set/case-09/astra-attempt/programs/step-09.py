# WHY: Generate fixed, knowledge-designed visual probes without accessing or evaluating network weights.
import numpy as np, json
from scipy.ndimage import gaussian_filter, map_coordinates
N=128
Y,X=np.mgrid[:N,:N]/2
rng=np.random.default_rng(93024)
def noise(r,sigma):
    a=gaussian_filter(r.normal(size=(N,N)),sigma)
    return a/max(a.std(),1e-8)
def ellipse(cx,cy,rx,ry,edge=.7):
    d=np.sqrt(((X-cx)/rx)**2+((Y-cy)/ry)**2)
    return np.clip((1-d)*min(rx,ry)/edge+.5,0,1)
def poly(points,edge=.7):
    p=np.array(points); a=np.ones((N,N))
    for i in range(len(p)):
        x1,y1=p[i];x2,y2=p[(i+1)%len(p)]
        d=((x2-x1)*(Y-y1)-(y2-y1)*(X-x1))/np.hypot(x2-x1,y2-y1)
        a=np.minimum(a,np.clip(d/edge+.5,0,1))
    return a
def paint(im,c,mask):
    if np.ndim(c)==1: c=np.broadcast_to(c,(N,N,3))
    return im*(1-mask[:,:,None])+c*mask[:,:,None]
def line(im,x1,y1,x2,y2,c,width=.4):
    vx,vy=x2-x1,y2-y1
    t=np.clip(((X-x1)*vx+(Y-y1)*vy)/(vx*vx+vy*vy),0,1)
    d=np.sqrt((X-x1-t*vx)**2+(Y-y1-t*vy)**2)
    return paint(im,c,np.clip((width-d)*2+.5,0,1))
def make(style,v):
    r=np.random.default_rng(7000+style*100+v)
    bgid=v%4
    bgcolors=[(.45,.46,.45),(.43,.49,.29),(.62,.50,.38),(.29,.36,.42)]
    base=np.array(bgcolors[bgid])
    bg=base+noise(r,9)[:,:,None]*.07+noise(r,2)[:,:,None]*.015
    if bgid==1:
        bg+=noise(r,5)[:,:,None]*np.array([.015,.045,.008])
    cat=style<4
    cx=32+r.uniform(-2,2); cy=28+r.uniform(-1.5,1.5)
    scale=r.uniform(.88,1.08)
    fur_fine=noise(r,(1.4,.35))
    fur_long=noise(r,(3.3,.45))
    soft=noise(r,3.3)
    a=r.uniform(-.025,.025)
    if style==0: # short, ticked, warm coat; large pointed ears
        colors=[(.55,.34,.19),(.65,.44,.25),(.43,.34,.26),(.64,.43,.32)]
        base=np.array(colors[v%4])+a
        tex=.028*fur_fine+.022*soft
        face=base+tex[:,:,None]
        face+=.05*np.exp(-((X-cx)**2+(Y-cy-4)**2)/140)[:,:,None]
        long=False
    elif style==1: # warm spotted/rosetted coat
        base=np.array([.65,.48,.29])+a
        face=base+(.035*fur_fine+.025*soft)[:,:,None]
        for _ in range(95):
            sx,sy=r.uniform(5,59),r.uniform(0,64)
            rad=r.uniform(.7,1.65)
            d=np.sqrt(((X-sx)/1.2)**2+(Y-sy)**2)
            ring=np.exp(-((d-rad)/.48)**2)*r.uniform(.12,.30)
            face-=ring[:,:,None]*np.array([1.,.9,.7])
        long=False
    elif style==2: # silver short spotted coat
        base=np.array([.60,.59,.55])+a
        if v%6==0: base=np.array([.54,.46,.33])+a
        face=base+(.035*fur_fine+.025*soft)[:,:,None]
        for _ in range(110):
            sx,sy=r.uniform(5,59),r.uniform(0,64)
            q=((X-sx)/r.uniform(.65,1.3))**2+((Y-sy)/r.uniform(.6,1.4))**2
            face-=np.exp(-q*1.6)[:,:,None]*r.uniform(.18,.38)
        long=False
    elif style==3: # long-furred gray/brown tabby, broad muzzle and ruff
        colors=[(.44,.42,.37),(.55,.43,.31),(.52,.53,.51),(.43,.37,.30)]
        base=np.array(colors[v%4])+a
        face=base+(.065*fur_long+.03*soft)[:,:,None]
        pat=np.sin(.8*(X-cx)+.55*np.sin(Y*.30))
        stripes=np.clip((pat-.2)*1.8,0,1)
        face-=stripes[:,:,None]*.14
        long=True
    else:
        long=style in [6,7]
        if style==6:
            colors=[(.69,.46,.23),(.14,.13,.12),(.47,.29,.17),(.75,.57,.34)]
            base=np.array(colors[v%4])+a
        elif style==7:
            base=np.array([.81,.80,.75])+a
        else:
            base=np.array([.62,.38,.21])+a
        face=base+((.055*fur_long if long else .022*fur_fine)+.025*soft)[:,:,None]
        if style in [4,5]:
            blaze=np.exp(-((X-cx)/(2.8+np.maximum(Y-cy+2,0)*.18))**2)
            blaze*=np.clip((Y-(cy-10))/8,0,1)
            face=face*(1-blaze[:,:,None]*.88)+np.array([.84,.81,.72])*blaze[:,:,None]*.88
            cap=np.clip((cy-3-Y)/9,0,.85)*np.clip((abs(X-cx)-4)/6,0,1)
            face=face*(1-cap[:,:,None])+.10*cap[:,:,None]
        if style==7:
            spotcol=np.array([.16,.15,.13]) if v%2==0 else np.array([.40,.25,.14])
            for _ in range(145):
                sx,sy=r.uniform(5,59),r.uniform(0,64)
                rad=r.uniform(.35,1.1)
                spot=np.exp(-((X-sx)**2+(Y-sy)**2)/(2*rad*rad))*.8
                face=face*(1-spot[:,:,None])+spotcol*spot[:,:,None]
            patch=np.exp(-((X-cx-7)**2/24+(Y-cy+2)**2/40))
            face=face*(1-patch[:,:,None]*.75)+spotcol*patch[:,:,None]*.75
    face=np.clip(face,0,1)
    if cat:
        rx=(13.7 if long else 11.8)*scale
        ry=(15.4 if long else 14)*scale
        body=ellipse(cx,57,20 if long else 15,25,1.2)
        bodyfur=face*.82
        if style==3 and v%3!=1:
            chest=np.exp(-((X-cx)/9)**2)*np.clip((Y-38)/10,0,1)
            bodyfur=bodyfur*(1-chest[:,:,None]*.8)+np.array([.76,.75,.69])*chest[:,:,None]*.8
        im=paint(bg,bodyfur,body)
        for sign in [-1,1]:
            ex=cx+sign*9*scale
            if sign<0:
                points=[(ex-5,cy-8),(ex-5.5,cy-24),(ex+6,cy-12)]
            else:
                points=[(ex-6,cy-12),(ex+5.5,cy-24),(ex+5,cy-8)]
            em=poly(points)
            im=paint(im,face*.79,em)
            inner=ellipse(ex+sign*.6,cy-16,2.5,5.5,.8)*em
            im=paint(im,np.array([.43,.29,.27]),inner*.62)
        sh=ellipse(cx,cy,rx,ry,.65 if not long else 1.4)
        if long:
            sh=np.clip(sh+.14*fur_long*np.exp(-((np.sqrt(((X-cx)/rx)**2+((Y-cy)/ry)**2)-1)/.1)**2),0,1)
        shade=.76+.24*np.sqrt(np.clip(1-((X-cx)/rx)**2,0,1))-.10*((Y-cy)/ry)
        im=paint(im,face*shade[:,:,None],sh)
        # Forehead and cheek tabby lines, absent on ticked warm coat.
        if style!=0:
            for dx in [-5,-2.2,2.2,5]:
                im=line(im,cx+dx,cy-12,cx+dx*.65,cy-5,np.array([.17,.16,.13]),.45)
            for s in [-1,1]:
                for dy in [-1,2]:
                    im=line(im,cx+s*7,cy+dy,cx+s*11,cy+dy-1,np.array([.18,.17,.14]),.45)
        # Muzzle, chin, eyes.
        mc=np.array([.70,.64,.51]) if style in [0,1] else np.array([.74,.72,.65])
        for s in [-1,1]:
            im=paint(im,mc,ellipse(cx+s*2.3,cy+7,4.1,3.7,.8)*.75)
            ex=cx+s*5.7; ey=cy-1.5
            im=paint(im,np.array([.10,.09,.065]),ellipse(ex,ey,3.1,1.9,.3))
            iris=np.array([.52,.54,.22]) if style!=1 else np.array([.58,.47,.17])
            im=paint(im,iris,ellipse(ex,ey,2.5,1.35,.3))
            im=paint(im,np.array([.025,.026,.022]),ellipse(ex,ey,.65,1.25,.25))
            im=paint(im,np.array([.9,.92,.86]),ellipse(ex-.6,ey-.5,.4,.3,.2)*.85)
        im=paint(im,np.array([.27,.18,.17]),poly([(cx-2,cy+5.2),(cx+2,cy+5.2),(cx,cy+7.2)]))
        im=line(im,cx,cy+7,cx,cy+9,np.array([.15,.12,.10]),.25)
        for s in [-1,1]:
            im=line(im,cx,cy+9,cx+s*2.5,cy+9.8,np.array([.15,.12,.10]),.25)
            for dy in [-1,1.5,3]:
                im=line(im,cx+s*3,cy+8,cx+s*14,cy+7+dy,np.array([.70,.69,.63]),.17)
    else:
        # Four fixed canine geometries: very long smooth ears, short smooth ears,
        # long curly ears, and narrow feathered/speckled head.
        if style==4: rx,ry,erx,ery,ecy=11.5,17.5,5.8,19.0,36
        elif style==5: rx,ry,erx,ery,ecy=12.0,15.2,5.8,12.0,30
        elif style==6: rx,ry,erx,ery,ecy=12.0,15.0,7.8,17.5,34
        else: rx,ry,erx,ery,ecy=10.5,18.0,5.7,16.0,33
        rx*=scale;ry*=scale
        body=ellipse(cx,61,21,26,1)
        bodyfur=face*.9
        if style in [4,5]:
            bodyfur=.15+.025*fur_fine[:,:,None]+np.zeros((N,N,3))
            chest=ellipse(cx,54,10,20,3)
            bodyfur=bodyfur*(1-chest[:,:,None])+np.array([.80,.78,.71])*chest[:,:,None]
        im=paint(bg,bodyfur,body)
        for s in [-1,1]:
            ear=ellipse(cx+s*(rx+.7),ecy,erx,ery,1.1 if long else .7)
            ec=face*.65
            if style in [4,5]:
                ec=np.array([.30,.17,.10])+(.02*fur_fine+.025*soft)[:,:,None]
                if v%3==1: ec*=.45
            elif style==6:
                ec=np.clip(face*.67+.055*fur_long[:,:,None],0,1)
            elif style==7:
                ec=np.array([.18,.15,.12])+(.04*fur_long+.05*soft)[:,:,None]
            im=paint(im,ec,ear)
        sh=ellipse(cx,cy,rx,ry,.8)
        shade=.78+.20*np.sqrt(np.clip(1-((X-cx)/rx)**2,0,1))-.08*((Y-cy)/ry)
        im=paint(im,face*shade[:,:,None],sh)
        muzzle_y=cy+10
        mc=np.array([.80,.77,.69]) if style in [4,5,7] else np.clip(base*1.12,0,1)
        for s in [-1,1]:
            m=ellipse(cx+s*3,muzzle_y,5.7,5.7,1.1)
            im=paint(im,mc+fur_fine[:,:,None]*.018,m*.93)
        for s in [-1,1]:
            ex=cx+s*5.9; ey=cy-2.3+(1 if style==4 else 0)
            im=paint(im,np.array([.19,.13,.09]),ellipse(ex,ey,3.2,2.5,.55))
            im=paint(im,np.array([.055,.043,.029]),ellipse(ex,ey,1.8,1.75,.3))
            im=paint(im,np.array([.64,.63,.58]),ellipse(ex-.5,ey-.6,.45,.35,.2))
            if style==4:
                im=line(im,ex-2,ey+1.7,ex+2,ey+1.9,np.array([.39,.21,.17]),.35)
        im=paint(im,np.array([.065,.057,.05]),ellipse(cx,muzzle_y-2.5,3.7,2.3,.45))
        im=paint(im,np.array([.24,.23,.21]),ellipse(cx-1,muzzle_y-3.5,1.5,.5,.5)*.55)
        im=line(im,cx,muzzle_y,cx,muzzle_y+3,np.array([.14,.11,.08]),.3)
        for s in [-1,1]:
            im=line(im,cx,muzzle_y+3,cx+s*4,muzzle_y+4,np.array([.14,.11,.08]),.35)
    # Fixed mild lighting, sensor noise and framing perturbations.
    im=np.clip(im*(.90+.15*X/64)+r.normal(0,.006,im.shape),0,1)
    im=im.reshape(64,2,64,2,3).mean((1,3))
    if v%2: im=im[:,::-1]
    return (im.transpose(2,0,1)*4-2).astype(np.float32).reshape(-1)
descs=[
"short ticked warm cat, pointed ears",
"warm rosetted short cat",
"silver spotted short cat",
"long gray/brown tabby cat, ruff",
"tricolor hound, very long smooth ears",
"tricolor hound, shorter smooth ears",
"solid dark/golden dog, long curly ears",
"white speckled dog, narrow feathered head"]
images=[];meta=[]
for v in range(24):
    for s in range(8):
        images.append(make(s,v))
        meta.append({'design':s,'description':descs[s],'variant':v,'background':v%4})
images=np.asarray(images)
np.save('/work/portrait_probes.npy',images)
json.dump(meta,open('/work/portrait_meta.json','w'))
for k in range(12):np.save(f'/work/portrait_batch{k}.npy',images[k*16:(k+1)*16])
print("Created",images.shape,"range",images.min(),images.max())
print("Each batch contains two variants of each of the eight fixed designs.")
