# WHY: Build a predetermined bank of procedural pet portraits, with no network evaluation or output-guided optimization.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
rng=np.random.default_rng(247019)
N=128
yy,xx=np.mgrid[:N,:N]
base=np.array([
 [.57,.38,.20],[.83,.81,.75],[.60,.37,.18],[.64,.44,.23],
 [.10,.105,.11],[.43,.46,.50],[.68,.47,.27],[.53,.51,.45],
 [.67,.58,.43],[.83,.80,.73],[.48,.47,.45],[.11,.09,.08],
 [.105,.10,.095],[.81,.77,.66],[.40,.45,.50],[.16,.16,.14]])
cats={0,3,4,5,7,13,14}; pointed=cats|{6,10,11,15}; long={8,9,10,12,13,15}
def ell(x,y,cx,cy,rx,ry):
    return ((x-cx)/rx)**2+((y-cy)/ry)**2
def blend(img,color,mask):
    return img*(1-mask[None])+color*mask[None]
def smoothmask(d,edge=.05):
    return np.clip((1-d)/edge+.5,0,1)
def triangle(x,y,pts):
    masks=[]
    for k in range(3):
        a=pts[k]; b=pts[(k+1)%3]; c=pts[(k+2)%3]
        z=(x-a[0])*(b[1]-a[1])-(y-a[1])*(b[0]-a[0])
        s=(c[0]-a[0])*(b[1]-a[1])-(c[1]-a[1])*(b[0]-a[0])
        masks.append(np.clip(z*np.sign(s)/2+.5,0,1))
    return np.minimum.reduce(masks)
meta=[]
for v in range(16):
    batch=[]
    for j in range(16):
        cx=64+rng.uniform(-8,8); cy=65+rng.uniform(-5,7)
        scale=rng.uniform(.8,1.15)
        rx=(31 if j in cats else 30)*scale
        if j in [1,5,10,12]: rx*=1.13
        ry=(35 if j in cats else 39)*scale
        x=xx.copy().astype(float); y=yy.copy().astype(float)
        # Random modest rotation, fixed independently of network behavior.
        ang=rng.uniform(-.12,.12)
        X=(x-cx)*np.cos(ang)+(y-cy)*np.sin(ang)+cx
        Y=-(x-cx)*np.sin(ang)+(y-cy)*np.cos(ang)+cy
        bgcol=np.array([[.33,.40,.25],[.64,.59,.48],[.35,.43,.48],[.78,.75,.68]])[v%4]
        bg=gaussian_filter(rng.normal(size=(3,N,N)),(0,9,9))
        bg=bg/(bg.std()+1e-8)*.10+bgcol[:,None,None]
        img=bg
        n=gaussian_filter(rng.normal(size=(N,N)),(.5,1.5) if j in long else (.45,.65))
        n/=n.std()
        coarse=gaussian_filter(rng.normal(size=(N,N)),4); coarse/=coarse.std()
        color=base[j]+rng.normal(0,.035,3)
        shade=.70+.27*np.sqrt(np.clip(1-ell(X,Y,cx,cy,rx*1.2,ry*1.2),0,1))
        fur=color[:,None,None]*shade[None]+(.045 if j not in long else .07)*n+.025*coarse
        if j in [3,7]:
            spots=gaussian_filter(rng.normal(size=(N,N)),1.3);spots/=spots.std()
            mark=np.clip((spots-.5)*1.2,0,.75)
            fur-=mark[None]*.28
            fur-=.15*np.maximum(0,np.cos((X-cx)/3+0.007*(Y-cy)**2))[None]*np.exp(-((Y-(cy-ry*.6))/12)**2)[None]
        if j in [1,2,8,9,13]:
            patches=gaussian_filter(rng.normal(size=(N,N)),9);patches/=patches.std()
            patch=np.clip((patches+.1)*1.4,0,1)
            if j in [1,9]:
                patch*=np.clip((np.abs(X-cx)-rx*.20)/8,0,1)
                fur=fur*(1-.85*patch[None])
            elif j==2:
                fur=fur*(1-.60*patch[None])
            elif j==8:
                fur=fur*(1-.45*patch[None])
            else:
                facepatch=np.exp(-ell(X,Y,cx,cy+5,rx*.65,ry*.50))
                fur-=.23*facepatch[None]
        if j==10:
            fur-=.17*np.clip((np.abs(X-cx)/rx-.25),0,1)[None]
        body=smoothmask(ell(X,Y,cx,cy+ry*1.5,rx*1.5,ry*1.3))
        img=blend(img,fur*.9,body)
        for s in [-1,1]:
            if j in pointed:
                tipx=cx+s*rx*(.83 if j!=6 else 1.05)
                tipy=cy-ry*(1.55 if j==6 else 1.30)
                e=triangle(X,Y,[(cx+s*rx*.25,cy-ry*.55),(cx+s*rx*1.02,cy-ry*.48),(tipx,tipy)])
                img=blend(img,fur*.73,e)
                ei=triangle(X,Y,[(cx+s*rx*.49,cy-ry*.66),(cx+s*rx*.85,cy-ry*.65),(tipx,tipy+ry*.22)])
                inner=np.array([.38,.25,.23])[:,None,None]+.02*n
                img=blend(img,inner,ei*.7)
            else:
                e=smoothmask(ell(X,Y,cx+s*rx*.95,cy-ry*.05,rx*.39,ry*(.80 if j in [2,8,9,12] else .43)))
                img=blend(img,fur*(.53 if j in [2,9] else .76),e)
        face=smoothmask(ell(X,Y,cx,cy,rx,ry),.06+(.06 if j in long else 0))
        if j in long:
            face=np.clip(face+0.10*n*np.exp(-((ell(X,Y,cx,cy,rx,ry)-1)/.15)**2),0,1)
        img=blend(img,fur,face)
        # Muzzle: lighter paired cheeks; broad white blaze on selected dogs.
        if j in [1,2,9]:
            blaze=np.exp(-((X-cx)/(rx*.23))**4)*smoothmask(ell(X,Y,cx,cy,rx,ry))
            img=blend(img,np.full((3,1,1),.83)+.025*n,blaze*.75)
        muzzle_y=cy+ry*(.40 if j in cats else .43)
        for s in [-1,1]:
            m=smoothmask(ell(X,Y,cx+s*rx*.20,muzzle_y,rx*(.31 if j in cats else .39),ry*.24),.16)
            light=(np.array([.76,.71,.61]) if j in [0,2,3,6,7,13] else color*1.25)
            if j in [1,9]:light=np.array([.88,.86,.80])
            if j==11:light=np.array([.54,.30,.13])
            img=blend(img,light[:,None,None]+.02*n,m*.75)
        ey=cy-ry*.14
        for s in [-1,1]:
            ex=cx+s*rx*.43
            e=smoothmask(ell(X,Y,ex,ey,rx*.225,ry*.12),.17)
            img=blend(img,np.full((3,1,1),.035),e)
            iriscol=np.array([.48,.54,.26]) if j in cats else np.array([.24,.16,.09])
            if j==13:iriscol=np.array([.25,.49,.65])
            iris=smoothmask(ell(X,Y,ex,ey,rx*.115,ry*.105),.2)
            img=blend(img,iriscol[:,None,None],iris)
            pupil=smoothmask(ell(X,Y,ex,ey,rx*(.034 if j in cats else .075),ry*.080),.2)
            img=blend(img,np.full((3,1,1),.015),pupil)
            glint=np.exp(-ell(X,Y,ex-rx*.045,ey-ry*.035,rx*.022,ry*.022))
            img=blend(img,np.full((3,1,1),.98),glint*.85)
            if j in [10,11]:
                brow=np.exp(-ell(X,Y,ex,ey-ry*.20,rx*.20,ry*.055))
                col=np.array([.64,.40,.21]) if j==11 else np.array([.66,.65,.60])
                img=blend(img,col[:,None,None],brow*.65)
        nose_y=cy+ry*.31
        if j in cats:
            nose=triangle(X,Y,[(cx-rx*.13,nose_y),(cx+rx*.13,nose_y),(cx,nose_y+ry*.13)])
        else:
            nose=smoothmask(ell(X,Y,cx,nose_y,rx*.22,ry*.13),.18)
        img=blend(img,np.array([.08,.055,.05])[:,None,None],nose)
        mouth=np.exp(-((Y-(nose_y+ry*.22+.06*np.abs(X-cx))) / 1.1)**2)*np.exp(-((X-cx)/(rx*.35))**6)
        img=blend(img,np.full((3,1,1),.07),mouth*.7)
        if j in cats:
            for s in [-1,1]:
                for k in range(3):
                    line=cy+ry*.45+(k-1)*ry*.10+(X-cx)*s*(k-1)*.12
                    whisk=np.exp(-((Y-line)/.65)**2)*np.clip((s*(X-cx)-rx*.23)/6,0,1)*np.clip((rx*1.25-s*(X-cx))/8,0,1)
                    img=blend(img,np.full((3,1,1),.79),whisk*.45)
        img+=rng.normal(0,.009,img.shape)
        img=gaussian_filter(img,(0,.55,.55))
        img=img.reshape(3,64,2,64,2).mean((2,4))
        batch.append(4*(np.clip(img,0,1)-.5))
        meta.append((v,j))
    np.save(f"/work/pets_{v}.npy",np.array(batch,dtype=np.float64))
np.save("/work/pets_meta.npy",np.array(meta))
print("Saved 16 fixed portrait batches (256 probes).")
