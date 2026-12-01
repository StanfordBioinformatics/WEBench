# WHY: Construct a fixed, non-optimized probe collection from general breed appearance knowledge.
# This code renders inputs only; it never evaluates or fits a network.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
import json, os
os.makedirs("/work/probes",exist_ok=True)
N=192
yy,xx=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
names=["Abyssinian","Basset Hound","Beagle","Bengal","Egyptian Mau",
       "English Cocker Spaniel","English Setter","Maine Coon"]
def noise(rng,scale):
    a=gaussian_filter(rng.normal(size=(N,N)),scale)
    return a/(a.std()+1e-8)
def sigmoid(a):
    return 1/(1+np.exp(-np.clip(a,-40,40)))
def ellipse(x,y,cx,cy,rx,ry,soft=.025):
    return sigmoid((1-((x-cx)/rx)**2-((y-cy)/ry)**2)/soft)
def triangle(x,y,pts,soft=.012):
    (a,b,c)=pts
    cross=lambda p,q:(q[0]-p[0])*(y-p[1])-(q[1]-p[1])*(x-p[0])
    s=np.sign((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))
    return sigmoid(s*cross(a,b)/soft)*sigmoid(s*cross(b,c)/soft)*sigmoid(s*cross(c,a)/soft)
def blend(im,col,mask):
    col=np.asarray(col)
    if col.ndim==1: col=col[None,None,:]
    return im*(1-mask[...,None])+col*mask[...,None]
def coat(j,x,y,rng):
    fine=noise(rng,.6); med=noise(rng,2.2); broad=noise(rng,9)
    if j==0:
        base=np.array([151,107,65.])+rng.normal(0,10,3)
        tex=6*fine+3*med+4*broad
        out=base[None,None,:]+tex[...,None]
        out-=np.exp(-((x/.32)**2+(y+.4)**2/.5))[...,None]*np.array([18,20,21])
    elif j in [3,4]:
        base=np.array([175,136,85.] if j==3 else [158,154,143.])+rng.normal(0,8,3)
        out=np.broadcast_to(base,(N,N,3)).copy()
        marks=np.zeros((N,N))
        for t in range(85 if j==3 else 100):
            cx,cy=rng.uniform(-1.6,1.6,2)
            r=rng.uniform(.025,.075) if j==3 else rng.uniform(.018,.06)
            d=((x-cx)/(r*rng.uniform(.7,1.5)))**2+((y-cy)/r)**2
            if j==3 and rng.random()<.7:
                m=np.exp(-((d-1)/.5)**2)
            else: m=np.exp(-d*1.5)
            marks=np.maximum(marks,m)
        out-=marks[...,None]*np.array([91,85,67] if j==3 else [94,91,83])
        out+=(5*fine+4*med)[...,None]
    elif j==7:
        if rng.random()<.22: base=np.array([133,132,125.])
        else: base=np.array([126,107,83.])
        stripe=(.5+.5*np.cos(x*32+3*np.sin(y*7)+med*.7))**7
        out=base[None,None,:]+(12*med+5*fine+8*broad)[...,None]
        out-=stripe[...,None]*np.array([44,40,32])
    elif j in [1,2]:
        base=np.array([171,117,64.])+rng.normal(0,9,3)
        out=base[None,None,:]+(5*fine+5*med+5*broad)[...,None]
        saddle=sigmoid((y-.35)*14)*sigmoid((np.abs(x)-.17)*18)
        out=blend(out,[40,34,29],saddle*.94)
        white=sigmoid((.11+np.maximum(y,0)*.17-np.abs(x))*35)
        out=blend(out,np.array([224,218,203])[None,None,:]+(4*fine+3*med)[...,None],white)
    elif j==5:
        r=rng.random()
        base=np.array([166,110,53.] if r<.55 else ([48,40,35.] if r<.85 else [145,83,45.]))
        out=base[None,None,:]+(5*fine+8*med+7*broad)[...,None]
        if r>.85:
            white=sigmoid((.13-np.abs(x))*30)*sigmoid((y+.1)*12)
            out=blend(out,[215,207,190],white)
    elif j==6:
        out=np.broadcast_to([216.,216.,204.],(N,N,3)).copy()
        marks=np.zeros((N,N))
        for t in range(170):
            cx,cy=rng.uniform(-1.7,1.7,2); r=rng.uniform(.012,.05)
            marks=np.maximum(marks,np.exp(-(((x-cx)/r)**2+((y-cy)/(r*1.5))**2)))
        patch=np.array([41.,41.,38.]) if rng.random()<.72 else np.array([107.,75.,46.])
        out=blend(out,patch,marks*.9)
        out+=(4*fine+3*med)[...,None]
    return np.clip(out,0,255)

def render(j,idx,texture=False):
    rng=np.random.default_rng(531173+idx*101+j*10007+(1000000 if texture else 0))
    # Background textures are independently selected, not breed-specific.
    outdoors=rng.random()<.5
    bg=np.array([97,116,77.] if outdoors else [153,143,128.])+rng.normal(0,23,3)
    im=bg[None,None,:]+(13*noise(rng,12)+7*noise(rng,3)+2*noise(rng,.7))[...,None]
    im+=yy[...,None]*rng.uniform(-20,20)
    if not outdoors:
        line=sigmoid((yy-rng.uniform(.1,.65))*50)
        im=blend(im,np.clip(bg*.72,0,255),line*.3)
    scale=rng.uniform(.78,1.12)
    if idx%4==0: scale*=.70
    ang=rng.uniform(-.16,.16)
    dx,dy=rng.uniform(-.12,.12,2)
    x=((xx-dx)*np.cos(ang)+(yy-dy)*np.sin(ang))/scale
    y=(-(xx-dx)*np.sin(ang)+(yy-dy)*np.cos(ang))/scale
    fur=coat(j,x,y,rng)
    if texture:
        mask=ellipse(x,y,0,0,.9,.9,.05)
        shade=1-.13*x+.07*noise(rng,10)
        im=blend(im,fur*shade[...,None],mask)
    else:
        cat=j in [0,3,4,7]
        shag=j in [5,7]
        edge=noise(rng,.8 if not shag else 1.3)*(.003 if not shag else .012)
        yhead=-.20 if idx%4==0 else -.08
        # Torso and chest.
        body=ellipse(x+edge,y,0,.70,.46 if cat else .52,.69,.025 if not shag else .05)
        bodyfur=fur*(.82+.12*np.cos(x*2))[...,None]
        im=blend(im,bodyfur,body)
        if j in [1,2,6] or (j==7 and idx%3==0):
            chest=ellipse(x,y,0,.72,.22,.42,.09)
            im=blend(im,[224,217,201],chest*body*.92)
        # Ears lie behind the head.
        if cat:
            er=.63 if j!=7 else .76
            for s in [-1,1]:
                pts=[(s*.44,yhead-.20),(s*.40,yhead-er),(s*.08,yhead-.33)]
                ear=triangle(x+edge,y,pts,.003 if j!=7 else .005)
                im=blend(im,fur*.82,ear)
                pts2=[(s*.37,yhead-.28),(s*.37,yhead-er+.12),(s*.17,yhead-.34)]
                inner=triangle(x,y,pts2,.004)
                im=blend(im,[132,102,91],inner*.65)
        else:
            ew,eh={1:(.235,.58),2:(.20,.40),5:(.255,.57),6:(.22,.48)}[j]
            for s in [-1,1]:
                ear=ellipse(x+edge,y,s*.43,yhead+.12,ew,eh,.035 if j!=5 else .065)
                if j in [1,2]: ecol=np.array([130,80,43.])[None,None,:]+noise(rng,3)[...,None]*7
                elif j==6: ecol=np.array([48,48,43.])[None,None,:]+noise(rng,2)[...,None]*9
                else: ecol=fur*.8
                fold=.86+.12*np.cos(x*39+np.sin(y*18)*1.5)
                im=blend(im,ecol*fold[...,None],ear)
        rx=.43 if cat else (.38 if j==6 else .42)
        ry=.41 if cat else .48
        face=ellipse(x+edge,y,0,yhead,rx,ry,.025 if not shag else .045)
        shade=np.clip(1-.15*x+.12*(yhead-y)-.18*(x/rx)**2,.57,1.2)
        im=blend(im,fur*shade[...,None],face)
        # Short forehead tabby markings.
        if j in [3,4,7]:
            for k in [-1,0,1]:
                streak=np.exp(-((x-k*.11)/(0.018 if j!=7 else .027))**2)
                streak*=sigmoid((y-(yhead-.37))*45)*sigmoid(((yhead-.12)-y)*45)
                im=blend(im,[54,47,38],streak*face*.65)
        # Soft cheek and muzzle planes.
        if cat:
            muzzlecol=np.array([186,164,131.] if j in [0,3] else [193,188,172.])
            if j==7: muzzlecol=np.array([191,178,155.])
            for s in [-1,1]:
                mu=ellipse(x,y,s*.095,yhead+.17,.13,.105,.13)
                im=blend(im,muzzlecol,mu*.8)
            chin=ellipse(x,y,0,yhead+.27,.14,.07,.15)
            im=blend(im,[210,202,181],chin*.7)
        else:
            mc=np.array([221,214,199.] if j in [1,2,6] else [171,119,67.])
            if j==5: mc=np.median(fur.reshape(-1,3),axis=0)*1.1
            for s in [-1,1]:
                mu=ellipse(x,y,s*.10,yhead+.26,.19,.18,.14)
                im=blend(im,mc,mu*.85)
        # Eyes with dark rims, colored iris, pupil, and catchlight.
        ey=yhead-.065
        for s in [-1,1]:
            ex=s*(.20 if cat else .19)
            rim=ellipse(x,y,ex,ey,.085 if cat else .065,.048 if cat else .050,.08)
            im=blend(im,[35,28,23],rim)
            iris=ellipse(x,y,ex,ey,.061 if cat else .045,.035,.08)
            ic=[125,139,71] if cat else [91,68,39]
            im=blend(im,ic,iris)
            pupil=ellipse(x,y,ex,ey,.012 if cat else .023,.032 if cat else .029,.06)
            im=blend(im,[10,12,10],pupil)
            glint=ellipse(x,y,ex-.014,ey-.013,.010,.009,.08)
            im=blend(im,[237,235,219],glint*.9)
        # Nose and mouth.
        if cat:
            nose=triangle(x,y,[( -.045,yhead+.14),(.045,yhead+.14),(0,yhead+.19)],.00035)
            im=blend(im,[111,66,57],nose)
            for s in [-1,1]:
                mouth=np.exp(-((y-(yhead+.225+s*x*.22))/.009)**2)*ellipse(x,y,s*.05,yhead+.23,.075,.034,.08)
                im=blend(im,[59,45,37],mouth*.7)
            for s in [-1,1]:
                for k in [-1,0,1]:
                    whisk=np.exp(-((y-(yhead+.19+k*.036+s*x*k*.10))/.003)**2)
                    whisk*=sigmoid((s*x-.13)*80)*sigmoid((.48-s*x)*80)
                    im=blend(im,[211,207,190],whisk*.38)
        else:
            nose=ellipse(x,y,0,yhead+.22,.105,.073,.05)
            im=blend(im,[25,24,21],nose)
            highlight=ellipse(x,y,-.025,yhead+.198,.044,.014,.1)
            im=blend(im,[112,105,92],highlight*.5)
            mouth=np.exp(-((y-(yhead+.385-.14*np.abs(x)))/.012)**2)*ellipse(x,y,0,yhead+.37,.19,.05,.1)
            im=blend(im,[58,43,35],mouth*.8)
    # Fixed photographic nuisances, independent of breed and outputs.
    exposure=rng.uniform(.80,1.14)
    wb=rng.uniform(.94,1.06,3)
    im=np.clip(im*exposure*wb[None,None,:],0,255)
    im=gaussian_filter(im,(rng.uniform(.35,1.0),rng.uniform(.35,1.0),0))
    im=im.reshape(64,3,64,3,3).mean((1,3))
    return ((im.transpose(2,0,1)/255-.5)/.25).astype(np.float32)
images=[]; manifest=[]
for i in range(64):
    for j in range(8):
        images.append(render(j,i))
        manifest.append({"breed":j,"name":names[j],"variant":i,"kind":"portrait"})
for i in range(16):
    for j in range(8):
        images.append(render(j,i,True))
        manifest.append({"breed":j,"name":names[j],"variant":i,"kind":"coat"})
images=np.asarray(images)
np.save("/work/probes/all.npy",images.reshape(len(images),-1))
for b in range(len(images)//16):
    np.save(f"/work/probes/batch{b:02d}.npy",images[b*16:(b+1)*16].reshape(16,-1))
json.dump(manifest,open("/work/probes/manifest.json","w"))
print("Prepared",images.shape,"in",len(images)//16,"fixed batches.")
print("Range:",float(images.min()),float(images.max()))
