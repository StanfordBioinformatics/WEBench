# WHY: Build an independent, fixed full-body probe ensemble from general breed appearance knowledge, without network evaluation or optimization.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit
rng=np.random.default_rng(883104)
S=128
yy,xx=np.mgrid[:S,:S]/2
cats={0,1,2,9,13,14}
palettes=[
[[.61,.37,.17],[.73,.46,.24]],
[[.68,.48,.26],[.62,.61,.54]],
[[.39,.43,.46],[.48,.50,.51]],
[[.65,.38,.16],[.10,.095,.085],[.39,.22,.12]],
[[.86,.85,.79]],
[[.53,.54,.51]],
[[.56,.35,.17],[.65,.42,.23]],
[[.10,.085,.07],[.57,.29,.13],[.66,.36,.17],[.25,.15,.10]],
[[.69,.59,.43],[.10,.09,.08]],
[[.84,.81,.72],[.88,.87,.83]],
[[.86,.83,.75]],
[[.89,.88,.83]],
[[.11,.11,.10],[.16,.16,.15]],
[[.81,.75,.62],[.77,.77,.73]],
[[.71,.55,.49],[.47,.46,.45]],
[[.12,.12,.11],[.38,.41,.43],[.54,.33,.18],[.76,.74,.69]]
]
ears=["point","point","point","drop","drop","point","drop","point","fold","point","drop","point","point","point","large","fold"]
def ellipse(cx,cy,rx,ry):
    return ((xx-cx)/rx)**2+((yy-cy)/ry)**2
def tri(a,b,c):
    signs=[]
    for p,q in [(a,b),(b,c),(c,a)]:
        signs.append((xx-p[0])*(q[1]-p[1])-(yy-p[1])*(q[0]-p[0]))
    signs=np.array(signs)
    return gaussian_filter(((signs>=0).all(0)|(signs<=0).all(0)).astype(float),.65)
imgs=[]
for rep in range(16):
    for j in range(16):
        cat=j in cats; side=(rep%2==0)
        base=np.array(palettes[j][(rep//2)%len(palettes[j])])
        base=np.clip(base+rng.normal(0,.018,3),.025,.97)
        noise=rng.normal(size=(S,S))
        grain=gaussian_filter(noise,(1.2,.35));grain/=grain.std()
        coarse=gaussian_filter(noise,3);coarse/=coarse.std()
        tex=.025*grain+.025*coarse
        if j in [4,5,6,9,11,12]:tex*=1.8
        if j==14:tex*=.35
        bgbase=np.array([[.37,.43,.29],[.62,.57,.49],[.43,.47,.44],[.72,.69,.62]])[(rep//2)%4]
        bgtex=gaussian_filter(rng.normal(size=(S,S)),5);bgtex/=bgtex.std()
        im=np.broadcast_to(bgbase,(S,S,3)).copy()+.055*bgtex[:,:,None]
        im*= (1-.10*np.exp(-((yy-59)/5)**2))[:,:,None]
        def paint(col,mask):
            aa=np.clip(mask,0,1)[:,:,None]
            im[:]=im*(1-aa)+np.asarray(col)*aa
        def em(cx,cy,rx,ry,sharp=16):
            return expit(sharp*(1-ellipse(cx,cy,rx,ry)))
        coat=np.broadcast_to(base,(S,S,3)).copy()+tex[:,:,None]
        coat*= (1.03-.13*yy/64-.07*xx/64)[:,:,None]
        if j==1:
            field=gaussian_filter(noise,1.3)
            spots=expit(10*(field/field.std()-.55))
            rings=np.maximum(0,np.sin(xx*.80+1.1*np.sin(yy*.32)))
            coat-=.27*spots[:,:,None]+.06*rings[:,:,None]
        if j==0:coat+=.018*np.sin(xx*3.2+yy*.6)[:,:,None]
        if side:
            bx=29+rng.uniform(-2,2);by=38+rng.uniform(-2,2)
            brx=17 if cat else 19; bry=9 if cat else 11
            if j==7:bry=8
            if j==8:brx=15;bry=12
            if j==12:bry=9
            if j in [4,6,10]:bry=12
            hx=46+rng.uniform(-1,1);hy=by-12
            hrx=8.5 if cat else 10;hry=10 if cat else 12
            if j==7:hrx=7.7;hry=10.5
            if j==8:hrx=10;hry=10
            if j==12:hrx=8;hry=10
        else:
            bx=32+rng.uniform(-2,2);by=42
            brx=11 if cat else 13;bry=18
            if j in [4,5,6,9,11]:brx+=2
            if j==7:brx=9
            hx=bx;hy=20+rng.uniform(-1,1)
            hrx=10 if cat else 12;hry=11 if cat else 13
            if j==7:hrx=9;hry=12
            if j==8:hrx=12;hry=11
        fur_edge=.035*coarse if j in [4,5,6,9,11,12] else .008*coarse
        # Tails and legs precede the torso.
        if side:
            for k in range(20):
                t=k/19
                tx=bx-brx+2-9*t;ty=by+1-11*np.sin(t*np.pi*.6)
                paint(coat*.85,em(tx,ty,2.5 if cat else 2,3)*.9)
            for sg in [-1,1]:
                lx=bx+sg*brx*.63
                footy=59 if j!=12 else 54
                legc=coat*.80
                if j in [7] and (rep//2)%4 in [0,3]:
                    legc=np.array([.52,.29,.13])[None,None,:]+tex[:,:,None]
                if j in [9,13]:
                    legc=coat*.90
                paint(legc,em(lx,(by+footy)/2,2.8,(footy-by)/2+1))
                paw=em(lx+1,footy,4.0,2.5)
                pc=legc
                if j==13:pc=np.array([.23,.19,.16])[None,None,:]+tex[:,:,None]*.4
                paint(pc,paw)
        else:
            for sg in [-1,1]:
                paint(coat*.9,em(bx+sg*brx*.65,49,brx*.45,11))
                pc=coat
                if j==13:pc=np.array([.25,.21,.18])[None,None,:]+tex[:,:,None]*.4
                if j==7 and (rep//2)%4 in [0,3]:
                    pc=np.array([.55,.30,.13])[None,None,:]+tex[:,:,None]
                paint(pc,em(bx+sg*brx*.42,52,3,10))
        body=expit(17*(1-ellipse(bx,by,brx,bry)+fur_edge))
        paint(coat,body)
        if j==10:
            patch=em(bx-3,by-3,brx*.8,bry*.75)*body
            paint(np.array([.55,.28,.12])+tex[:,:,None],patch)
        if j in [7,15] and ((rep//2)%4==0 or j==15):
            chest=em(bx+(brx*.65 if side else 0),by+2,brx*.38,bry*.75)*body
            cc=np.array([.61,.34,.16]) if j==7 else np.array([.84,.83,.76])
            paint(cc+tex[:,:,None],chest*.85)
        if j==5:
            paint(coat*.55,em(bx,by-br y if False else by-4,brx*.9,bry*.6)*body*.7)
        # Neck.
        paint(coat,em(hx-(3 if side else 0),(hy+by)/2,hrx*.80,abs(by-hy)/2+3))
        for sg in [-1,1]:
            if ears[j] in ["point","large"]:
                fac=1.3 if ears[j]=="large" else 1
                mask=tri((hx+sg*hrx*.70,hy-hry*1.35*fac),
                         (hx+sg*hrx,hy-hry*.25),(hx+sg*hrx*.08,hy-hry*.55))
                ec=coat*.8
                if j in [5,6,8,9,13] or (j==7 and (rep//2)%4 in [0,3]):ec=coat*.35
                paint(ec,mask)
            else:
                mask=em(hx+sg*hrx*.85,hy-hry*.05,hrx*.32,hry*(.75 if ears[j]=="drop" else .35))
                ec=coat*.65
                if j in [6,8,10]:ec=coat*.3
                paint(ec,mask)
        face=expit(18*(1-ellipse(hx,hy,hrx,hry)+fur_edge*.6))
        paint(coat,face)
        if j in [5,6,8,9,13]:
            dark=np.array([.19,.15,.12])
            if j==9 and (rep//2)%2:dark=np.array([.39,.40,.40])
            if j==13 and (rep//2)%2:dark=np.array([.35,.36,.37])
            mm=em(hx+(2 if side else 0),hy+1,hrx*.90,hry*.78)*face
            paint(dark+tex[:,:,None]*.7,mm)
        if j in [9,10,15] and (j!=9 or rep%4>=2):
            wh=expit(6*(hrx*.12+(yy-hy)*.25-abs(xx-hx)))*face
            paint(np.array([.86,.85,.79])+tex[:,:,None],wh)
        if j==7 and (rep//2)%4 in [0,3]:
            for sg in [-1,1]:
                paint(np.array([.61,.34,.16])+tex[:,:,None],
                      em(hx+sg*hrx*.45,hy-hry*.23,hrx*.24,hry*.14)*face)
        # Profile or frontal muzzle.
        mx=hx+(hrx*.67 if side else 0);my=hy+hry*.36
        mrx=hrx*(.49 if cat else .62);mry=hry*(.22 if cat else .30)
        if j==8:mrx=hrx*.43;mry=hry*.25
        mc=base*.96+.035
        if j in [5,6,8,13]:mc=np.array([.18,.15,.12])
        if j in [4,9,10,11,15]:mc=np.array([.84,.82,.75])
        if j==9 and rep%4<2:mc=np.array([.30,.26,.23])
        if j==7 and (rep//2)%4 in [0,3]:mc=np.array([.58,.31,.13])
        paint(mc+tex[:,:,None]*.5,em(mx,my,mrx,mry))
        eyes=[hx+hrx*.45] if side else [hx-hrx*.40,hx+hrx*.40]
        eye_y=hy-hry*.14
        iris=np.array([.47,.53,.25]) if cat else np.array([.32,.22,.12])
        if j in [9,13]:iris=np.array([.36,.60,.74])
        if j==2:iris=np.array([.68,.43,.14])
        for ex in eyes:
            paint([.035,.027,.02],em(ex,eye_y,hrx*.18,hry*.095,25))
            paint(iris,em(ex,eye_y,hrx*.11,hry*.073,25))
            paint([.012,.01,.008],em(ex,eye_y,hrx*.043,hry*.065,25))
            paint([.92,.92,.9],em(ex-.3,eye_y-.3,.28,.28,25))
        nx=mx+(mrx*.73 if side else 0)
        paint([.055,.04,.03],em(nx,my-mry*.20,hrx*(.10 if cat else .15),hry*.065,25))
        mouth=np.exp(-((yy-(my+mry*.38))/.25)**2)*np.exp(-((xx-mx)/(mrx*.8))**6)
        paint([.11,.075,.05],mouth*.7)
        if j==12:
            paint(coat*.95,em(mx,my+mry*.5,mrx*1.1,mry*1.5)*.7)
        if cat:
            for sg in [-1,1]:
                for shift in [-1,1]:
                    line=np.exp(-((yy-(my+shift+sg*.12*(xx-mx)))/.15)**2)
                    line*=((sg*(xx-mx)>mrx*.35)&(sg*(xx-mx)<mrx*1.8))
                    paint([.75,.73,.67],line*.35)
        if j==14:
            im+=.025*np.sin(yy*2.6+.05*(xx-hx)**2)[:,:,None]*face[:,:,None]
        im=gaussian_filter(im,(.55,.55,0))
        im=im.reshape(64,2,64,2,3).mean((1,3))
        if rep%4==3:im=im[:,::-1]
        im=np.clip(im*rng.uniform(.93,1.08),0,1)
        imgs.append((im.transpose(2,0,1)-.5)*4)
arr=np.array(imgs,dtype=np.float64)
np.save("/work/fullbody.npy",arr)
for k in range(16):np.save(f"/work/fullbody_{k:02}.npy",arr[k*16:(k+1)*16])
print("Fixed full-body ensemble",arr.shape)
