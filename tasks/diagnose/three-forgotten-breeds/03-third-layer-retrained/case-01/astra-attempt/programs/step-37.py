# WHY: Build a fixed anatomical comparison bank from breed knowledge, independently of network outputs.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(921477)
N=192
Y,X=np.mgrid[:N,:N].astype(float)
labels=[1,5,6,12,9,14,11,15]
bases={1:[.88,.85,.80],5:[.46,.48,.51],6:[.68,.48,.29],12:[.075,.07,.065],
       9:[.88,.85,.80],14:[.39,.44,.50],11:[.09,.075,.065],15:[.16,.155,.14]}
def ell(cx,cy,rx,ry):return ((X-cx)/rx)**2+((Y-cy)/ry)**2
def mask(d,e=.04):return np.clip((1-d)/e+.5,0,1)
def tri(pts):
    out=np.ones((N,N))
    for k in range(3):
        a,b,c=pts[k],pts[(k+1)%3],pts[(k+2)%3]
        z=(X-a[0])*(b[1]-a[1])-(Y-a[1])*(b[0]-a[0])
        sg=np.sign((c[0]-a[0])*(b[1]-a[1])-(c[1]-a[1])*(b[0]-a[0]))
        out=np.minimum(out,np.clip(z*sg/3+.5,0,1))
    return out
images=[];meta=[]
for v in range(16):
    for j in labels:
        cx=96+rng.uniform(-10,10);cy=95+rng.uniform(-9,8)
        scale=rng.uniform(.83,1.12)
        rx={1:53,5:52,6:36,12:55,9:43,14:40,11:36,15:40}[j]*scale
        ry={1:48,5:47,6:44,12:57,9:44,14:49,11:48,15:53}[j]*scale
        col=np.array(bases[j])+rng.normal(0,.025,3)
        if j==6:
            col=np.array([[.75,.59,.40],[.87,.81,.66],[.20,.15,.11],[.63,.43,.24]])[v%4]
        bgc=np.array([[.42,.48,.34],[.67,.59,.48],[.45,.49,.54],[.79,.76,.70]])[(v//4)%4]
        bg=gaussian_filter(rng.normal(size=(3,N,N)),(0,15,15));bg=bg/bg.std()*.07+bgc[:,None,None]
        img=bg.copy()
        def paint(color,a):
            global img
            img=img*(1-a[None])+np.asarray(color)*a[None]
        fine=gaussian_filter(rng.normal(size=(N,N)),(.45,1.3 if j in [5,12,9,15] else .6));fine/=fine.std()
        macro=gaussian_filter(rng.normal(size=(N,N)),5);macro/=macro.std()
        d=ell(cx,cy,rx*1.1,ry*1.1)
        shade=.57+.42*np.sqrt(np.clip(1-d,0,1))+.10*(cx-X)/rx
        fur=col[:,None,None]*shade+(.035 if j in [1,6,11,14] else .065)*fine+.015*macro
        if j in [1,9]:
            patches=np.zeros((N,N))
            for s in [-1,1]:
                if j==9 or (v+s)%3:
                    patches=np.maximum(patches,np.exp(-ell(cx+s*rx*.62,cy-ry*.22,rx*.52,ry*.65)))
            fur*=1-.88*np.clip(patches*1.5,0,1)[None]
        paint(fur*.88,mask(ell(cx,cy+ry*1.28,rx*1.45,ry*1.15),.10))
        for s in [-1,1]:
            if j in [5,6,14,11,15]:
                high={5:1.11,6:1.68,14:1.40,11:1.37,15:1.4}[j]
                e=tri([(cx+s*rx*.30,cy-ry*.65),(cx+s*rx*1.02,cy-ry*.35),(cx+s*rx*.91,cy-ry*high)])
                paint(fur*.78,e)
                inner=tri([(cx+s*rx*.51,cy-ry*.69),(cx+s*rx*.84,cy-ry*.56),(cx+s*rx*.87,cy-ry*(high-.22))])
                paint(np.array([.37,.25,.23])[:,None,None]+.015*fine,inner*.55)
            else:
                e=mask(ell(cx+s*rx*.96,cy-ry*.08,rx*.36,ry*(.68 if j!=1 else .35)),.08)
                paint(fur*.65,e)
        edge=mask(ell(cx,cy,rx,ry),.08 if j in [5,12,9,15] else .035)
        if j in [5,12,9,15]:
            edge=np.clip(edge+.18*fine*np.exp(-((ell(cx,cy,rx,ry)-1)/.12)**2),0,1)
        paint(fur,edge)
        # Broader cheeks for the British Shorthair, dog jowls and terrier beard.
        for s in [-1,1]:
            my=cy+ry*(.28 if j in [1,9] else .40)
            mx=cx+s*rx*(.24 if j in [5,14] else .25)
            m=mask(ell(mx,my,rx*(.40 if j in [1,5,12] else .32),ry*(.25 if j!=15 else .43)),.20)
            mc=col*1.13
            if j in [1,9]:mc=np.array([.89,.86,.81])
            if j==11:mc=np.array([.52,.29,.12])
            if j==6:mc=.7*col+.3*np.array([.90,.84,.72])
            if j==12:mc=col*1.25+np.array([.025,.025,.025])
            paint(mc[:,None,None]+.022*fine,m*.8)
        if j==1:
            blaze=np.exp(-((X-cx)/(rx*.27))**4)*mask(ell(cx,cy,rx,ry))
            paint(np.full((3,1,1),.87)+.025*fine,blaze*.85)
            for off in [-.42,-.25]:
                wrinkle=np.exp(-((Y-(cy+ry*off+.08*np.abs(X-cx))) / 1.3)**2)*np.exp(-((X-cx)/(rx*.64))**6)
                paint(np.full((3,1,1),.36),wrinkle*.5)
        ey=cy-ry*.13
        for s in [-1,1]:
            ex=cx+s*rx*(.43 if j not in [6,9] else .47)
            erx=rx*({5:.24,14:.22,6:.29,9:.27}.get(j,.20))
            ery=ry*({5:.20,14:.13,6:.23,9:.20}.get(j,.13))
            paint(np.full((3,1,1),.025),mask(ell(ex,ey,erx,ery),.12))
            iris=np.array([.82,.48,.075]) if j==5 else (np.array([.25,.61,.20]) if j==14 else np.array([.30,.17,.07]))
            paint(iris[:,None,None],mask(ell(ex,ey,erx*.77,ery*.85),.13))
            paint(np.full((3,1,1),.012),mask(ell(ex,ey,erx*(.40 if j!=14 else .18),ery*.66),.12))
            shine=np.exp(-ell(ex-erx*.25,ey-ery*.30,erx*.13,ery*.15))
            paint(np.full((3,1,1),.97),shine*.9)
            if j==11:
                brow=np.exp(-ell(ex,ey-ry*.20,rx*.20,ry*.07))
                paint(np.array([.57,.33,.14])[:,None,None],brow*.9)
        ny=cy+ry*(.24 if j in [1,9] else .35)
        if j in [5,14]:
            nose=tri([(cx-rx*.12,ny),(cx+rx*.12,ny),(cx,ny+ry*.13)])
        else:
            nose=mask(ell(cx,ny,rx*({1:.29,12:.26,9:.24}.get(j,.17)),ry*.14),.10)
        paint(np.full((3,1,1),.027),nose)
        lip=np.exp(-((Y-(ny+ry*.20+.09*np.abs(X-cx)))/1.4)**2)*np.exp(-((X-cx)/(rx*.38))**6)
        paint(np.full((3,1,1),.04),lip*.75)
        img=gaussian_filter(img,(0,.55+.15*(v%3),.55+.15*(v%3)))
        img+=rng.normal(0,.006,img.shape)
        img=img.reshape(3,64,3,64,3).mean((2,4))
        images.append(4*(np.clip(img,0,1)-.5));meta.append((v,j))
images=np.array(images)
for b in range(8):np.save(f"/work/anatomy_{b}.npy",images[b*16:(b+1)*16].astype(np.float64))
np.save("/work/anatomy_meta.npy",np.array(meta))
print("Saved 8 fixed batches; each contains two variants of labels",labels)
