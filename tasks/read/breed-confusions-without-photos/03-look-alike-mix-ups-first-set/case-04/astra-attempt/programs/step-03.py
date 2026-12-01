# WHY: Construct fixed, procedural visual probes from breed morphology, before observing any EXECUTE results.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from scipy.special import expit
import json
N=128
yy,xx=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
breeds=['Abyssinian','Basset Hound','Beagle','Bengal','Egyptian Mau','English Cocker Spaniel','English Setter','Maine Coon']
def make(j,k):
    rng=np.random.default_rng(31000+1000*j+k)
    bgcols=np.array([[111,129,81],[171,155,130],[151,157,161],[203,196,183],
                     [82,103,64],[114,91,77],[183,177,164],[98,112,123]],float)
    bg=bgcols[k%8]
    noise=gaussian_filter(rng.normal(size=(N,N)),9)
    noise=noise/(noise.std()+1e-8)
    img=np.clip(bg+noise[:,:,None]*13 + yy[:,:,None]*rng.uniform(-12,12),0,255)
    theta=rng.uniform(-.13,.13)
    scale=[.88,1.05,1.20,1.40][(k//8)%4]
    x=(xx*np.cos(theta)+yy*np.sin(theta))/scale-rng.uniform(-.07,.07)
    y=(-xx*np.sin(theta)+yy*np.cos(theta))/scale+rng.uniform(-.06,.06)
    if k%2: x=-x
    light=.91+.10*(-.65*x-.35*y)+.035*noise
    fine=gaussian_filter(rng.normal(size=(N,N)),(.35,.65))
    fur=fine/(fine.std()+1e-8)
    longfur=gaussian_filter(rng.normal(size=(N,N)),(2.5,.35))
    longfur=longfur/(longfur.std()+1e-8)
    def ell(cx,cy,rx,ry,edge=.025,rag=0):
        r=np.sqrt(((x-cx)/rx)**2+((y-cy)/ry)**2)
        if rag: r=r+rag*np.sin(np.arctan2(y-cy,x-cx)*49)+rag*.5*fur
        return expit((1-r)/edge)
    def poly(v,edge=.008):
        val=np.ones((N,N))
        area=sum(v[a][0]*v[(a+1)%len(v)][1]-v[(a+1)%len(v)][0]*v[a][1] for a in range(len(v)))
        sign=1 if area>0 else -1
        for a in range(len(v)):
            p,q=v[a],v[(a+1)%len(v)]
            cross=sign*((q[0]-p[0])*(y-p[1])-(q[1]-p[1])*(x-p[0]))
            val*=expit(cross/(edge*np.hypot(q[0]-p[0],q[1]-p[1])))
        return val
    def paint(mask,color,shade=False):
        nonlocal img
        c=np.asarray(color,dtype=float)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3)).copy()
        if shade: c=c*light[:,:,None]
        a=np.clip(mask,0,1)[:,:,None]
        img=img*(1-a)+c*a
    def coat(color,long=False,amp=7):
        return np.asarray(color)[None,None,:]+(amp*(longfur if long else fur))[:,:,None]
    def line(x1,y1,x2,y2,width):
        t=np.clip(((x-x1)*(x2-x1)+(y-y1)*(y2-y1))/((x2-x1)**2+(y2-y1)**2+1e-9),0,1)
        d=np.hypot(x-(x1+t*(x2-x1)),y-(y1+t*(y2-y1)))
        return expit((width-d)/.004)
    cat=j in [0,3,4,7]
    if cat:
        if j==0: base=np.array([164,115,70.])+rng.normal(0,8,3)
        elif j==3: base=np.array([179,139,89.])+rng.normal(0,8,3)
        elif j==4: base=np.array([164,166,158.])+rng.normal(0,7,3)
        else:
            base=np.array([[139,122,102],[113,111,104],[155,137,110],[106,97,85]])[k%4]+rng.normal(0,7,3)
        long=j==7
        texture=coat(base,long,9 if long else 6)
        marking=np.zeros((N,N))
        if j in [3,4]:
            rr=np.random.default_rng(72000+j*100+k)
            for s in range(75):
                cx,cy=rr.uniform(-.5,.5),rr.uniform(-.9,1.1)
                rx,ry=rr.uniform(.016,.045),rr.uniform(.018,.06)
                r=((x-cx)/rx)**2+((y-cy)/ry)**2
                mark=np.exp(-r*1.7)
                if j==3:
                    mark=np.maximum(0,np.exp(-r*.8)-.83*np.exp(-r*3.5))
                    mark*=1.7
                marking=np.maximum(marking,mark)
        elif j==7:
            marking=.5*(1+np.cos(37*x+5*np.sin(9*y)+3*y))
            marking=marking**5*.73
        else:
            marking=.13*np.clip(fur,0,2)
        texture=texture*(1-.61*marking[:,:,None])
        body=ell(.01,.55,.34 if not long else .40,.65,rag=.022 if long else .004)
        paint(body,texture,True)
        for sx in [-1,1]:
            paint(ell(sx*.18,.87,.105,.33,rag=.015 if long else .002),texture,True)
        if long:
            paint(ell(0,.14,.44,.50,rag=.04),coat(base*1.15,True,12),True)
        for sx in [-1,1]:
            v=[(sx*.14,-.46),(sx*.33,-.83 if long else -.75),(sx*.39,-.31)]
            ear=poly(v)
            paint(ear,texture,True)
            inner=poly([(sx*.205,-.45),(sx*.321,-.67),(sx*.345,-.36)])
            paint(inner*.65,[135,101,91],True)
            if long:
                paint(line(sx*.33,-.72,sx*.34,-.89,.007),base*.55,True)
        face=ell(0,-.24,.345 if long else .325,.365,rag=.02 if long else .004)
        paint(face,texture,True)
        if j in [3,4,7]:
            for sx in [-1,1]:
                for off in [-.08,0,.08]:
                    paint(line(sx*.05+off,-.54,sx*.105+off*.7,-.34,.013)*face*.8,base*.32,True)
                for off in [0,.075]:
                    paint(line(sx*.16,-.18+off,sx*.32,-.23+off,.011)*face*.9,base*.3,True)
        else:
            paint(ell(0,-.43,.12,.20)*face*.15,base*.55,True)
        muzzlecol=base*.50+np.array([125,120,107])
        for sx in [-1,1]:
            paint(ell(sx*.075,-.006,.12,.10),coat(muzzlecol,False,3),True)
            eye=ell(sx*.135,-.265,.077,.039)
            paint(ell(sx*.135,-.265,.086,.047),[39,34,27])
            ec=[149,159,79] if j!=7 else [159,152,71]
            paint(eye,ec,True)
            paint(ell(sx*.135,-.265,.012,.034),[14,19,13])
            paint(ell(sx*.12,-.277,.012,.011),[234,236,217])
            for off in [-.035,0,.035]:
                paint(line(sx*.09,.018+off,sx*.38,.03+off*1.8,.002)*.55,[224,220,205])
        paint(poly([(-.040,-.060),(.040,-.060),(0,-.015)]),[116,71,68])
        paint(line(0,-.015,0,.035,.004),[65,48,40])
        for sx in [-1,1]:
            paint(line(0,.035,sx*.067,.050,.003),[69,50,40])
    else:
        isgold=j==5
        long=j in [5,6]
        if j in [1,2]: base=np.array([155,101,56.])+rng.normal(0,7,3)
        elif j==5: base=np.array([[171,112,54],[156,93,43],[187,139,78],[60,48,37]])[k%4]+rng.normal(0,6,3)
        else: base=np.array([211,210,198.])+rng.normal(0,6,3)
        white=np.array([218,215,199.])
        dark=np.array([43,39,33.])
        texture=coat(base,long,9 if long else 5)
        body=ell(.015,.59,.39,.64,rag=.023 if long else .003)
        if j in [1,2]:
            paint(body,coat(white,False,5),True)
            paint(body*expit((x+.1)/.05)*expit((.70-y)/.04),coat(dark,False,5),True)
        elif j==5: paint(body,texture,True)
        else:
            rr=np.random.default_rng(83000+k)
            spots=np.zeros((N,N))
            for q in range(210):
                cx,cy=rr.uniform(-.5,.5),rr.uniform(-.8,1.1)
                r=rr.uniform(.005,.026)
                spots=np.maximum(spots,np.exp(-((x-cx)**2+(y-cy)**2)/(r*r)))
            texture=texture*(1-.72*spots[:,:,None])
            paint(body,texture,True)
        for sx in [-1,1]:
            paint(ell(sx*.20,.88,.09,.29,rag=.01 if long else .002),texture if isgold else coat(white,False,6),True)
        # Ears behind face; lengths and textures fixed by breed morphology.
        earlen={1:.41,2:.26,5:.38,6:.30}[j]
        earx={1:.34,2:.32,5:.35,6:.33}[j]
        earcolor=base*.62 if j in [1,2,5] else (np.array([70,66,60]) if k%2 else np.array([130,96,64]))
        eartex=coat(earcolor,long,12 if long else 5)
        if long:
            eartex*= (1+.10*np.cos(54*x+2*np.sin(20*y)))[:,:,None]
        for sx in [-1,1]:
            paint(ell(sx*earx,-.10,.15,earlen,rag=.025 if long else .002),eartex,True)
        facerx=.285 if j==1 else .285 if j==2 else .28 if j==5 else .26
        face=ell(0,-.23,facerx,.38,rag=.01 if long else .002)
        paint(face,texture,True)
        if j in [1,2]:
            blaze=expit(((.045 if j==1 else .027)+.05*np.maximum(y+.35,0)-np.abs(x))/.008)
            paint(face*blaze,coat(white,False,4),True)
        if j==6:
            for sx in [-1,1]:
                if (k+int(sx))%3!=0:
                    paint(ell(sx*.15,-.32,.13,.22)*face*.85,eartex,True)
        for sx in [-1,1]:
            ex=sx*.125; ey=-.27 if j!=1 else -.245
            paint(ell(ex,ey,.060,.042),[61,47,34],True)
            if j==1: paint(ell(ex,ey+.015,.059,.031),[130,84,74],True)
            paint(ell(ex,ey,.043,.031),[91,64,37])
            paint(ell(ex,ey,.025,.028),[18,17,14])
            paint(ell(ex-.010,ey-.012,.009,.008),[227,225,206])
            if j in [1,2]: paint(ell(ex,ey-.07,.064,.023)*.5,base*1.25,True)
        mcol=white if j in [1,2,6] else base*1.15
        my=.025 if j!=6 else .055
        for sx in [-1,1]:
            paint(ell(sx*.074,my,.13,.115 if j!=1 else .145),coat(mcol,long,5),True)
        paint(ell(0,my-.035,.086,.056),[28,27,25])
        paint(ell(-.021,my-.052,.026,.010)*.6,[114,109,102])
        paint(line(0,my+.015,0,my+.095,.006),[66,54,43])
        for sx in [-1,1]:
            paint(line(0,my+.095,sx*.13,my+.095,.004),[77,62,48])
        if k%4==0:
            paint(ell(0,my+.15,.045,.07),[172,106,111],True)
    # Fixed mild optical blur and sensor variation, not chosen using model behavior.
    img=gaussian_filter(img,(rng.uniform(.35,.65),rng.uniform(.35,.65),0))
    img+=rng.normal(0,1.4,img.shape)
    img=np.clip(img,0,255).reshape(64,2,64,2,3).mean((1,3))
    return img.astype(np.float32)
images=np.stack([make(j,k) for k in range(32) for j in range(8)])
inputs=((images/255-.5)/.25).transpose(0,3,1,2).reshape(-1,12288)
np.save('/work/fixed_breed_probes.npy',inputs.astype(np.float32))
np.save('/work/fixed_breed_pixels.npy',images)
np.save('/work/fixed_breed_ids.npy',np.tile(np.arange(8),32))
print("Saved",inputs.shape,"fixed probes; order: variant 0 breeds 0..7, variant 1 breeds 0..7, etc.")
# Coarse luminance sketches of the first eight probes, for renderer inspection only.
chars=np.array(list(" .:-=+*#%@"))
for j in range(8):
    v=images[j].mean(2).reshape(16,4,16,4).mean((1,3))
    print(breeds[j])
    print('\n'.join(''.join(chars[np.minimum(9,(row/256*10).astype(int))]) for row in v))
