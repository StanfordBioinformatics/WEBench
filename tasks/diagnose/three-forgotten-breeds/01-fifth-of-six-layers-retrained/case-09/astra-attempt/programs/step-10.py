# WHY: Build a predetermined synthetic portrait bank without evaluating or optimizing against the network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(81642)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
def sig(z): return 1/(1+np.exp(-np.clip(z,-60,60)))
def ellipse(x,y,cx,cy,rx,ry,edge=.035):
    return sig((1-((x-cx)/rx)**2-((y-cy)/ry)**2)/edge)
def tri(x,y,points,edge=.02):
    a,b,c=np.array(points)
    z=[]
    area=np.cross(b-a,c-a)
    for p,q in [(a,b),(b,c),(c,a)]:
        z.append(((q[0]-p[0])*(y-p[1])-(q[1]-p[1])*(x-p[0]))*np.sign(area))
    return sig(np.minimum.reduce(z)/edge)
def noise(sigmas):
    a=np.zeros((64,64))
    for s,amp in sigmas:
        n=gaussian_filter(rng.normal(size=(64,64)),s)
        a+=amp*n/(n.std()+1e-8)
    return a
def draw(j):
    cat=j in [2,3,4,6,9,12,13,15]
    angle=rng.uniform(-.13,.13); cs=np.cos(angle); sn=np.sin(angle)
    scale=rng.uniform(.88,1.06)
    x=(cs*xx-sn*yy-rng.uniform(-.09,.09))/scale
    y=(sn*xx+cs*yy-rng.uniform(-.07,.07))/scale
    bgc=rng.uniform(.15,.7,3)
    im=np.clip(bgc[None,None,:]+noise([(5,.12),(1,.025)])[:,:,None],0,1)
    warm=np.array([.62,.39,.20]); white=np.array([.86,.84,.79])
    grey=np.array([.42,.45,.46]); dark=np.array([.12,.10,.085])
    colors=[warm,warm,np.array([.65,.47,.26]),dark,grey,warm,grey,
            np.array([.27,.20,.15]),white,white,np.array([.78,.52,.24]),
            np.array([.66,.56,.41]),white,grey,np.array([.72,.40,.19]),np.array([.73,.65,.5])]
    color=colors[j]*rng.uniform(.82,1.1)
    rx=.48 if cat else .44; ry=.48 if cat else .58
    if j in [4,9,10,11]:rx+=.08;ry-=.025
    if j in [0,7,15]:rx-=.04;ry+=.035
    fur=noise([(.4,.024),(1,.035),(3,.035)])
    if j in [8,9,10,12]:fur+=noise([(.5,.035),(2,.025)])
    shade=.12*(1-(x/rx)**2-.6*((y+.04)/ry)**2)+.045*x
    coat=np.clip(color[None,None,:]+(fur+shade)[:,:,None],0,1)
    face=ellipse(x,y,0,-.04,rx,ry,edge=.06)
    body=ellipse(x,y,0,.85,rx*1.5,.7,.07)
    def paint(mask,col):
        nonlocal im
        a=np.asarray(col)
        if a.ndim==1:a=np.broadcast_to(a,im.shape)
        im=im*(1-mask[:,:,None])+a*mask[:,:,None]
    paint(body,coat*.9)
    # Coats and markings are specified from general breed descriptions.
    if j in [0,1]:
        blaze=ellipse(x,y,0,-.1,.13,.50,.12)
        coat=coat*(1-blaze[:,:,None])+np.clip(white+fur[:,:,None],0,1)*blaze[:,:,None]
    if j in [2,6]:
        pat=np.zeros((64,64))
        for t in range(40):
            cx,cy=rng.uniform(-.6,.6,2)
            rr=rng.uniform(.025,.065)
            q=((x-cx)/rr)**2+((y-cy)/(rr*.65))**2
            mark=np.exp(-(q-(.7 if j==2 else 0))**2/(.3 if j==2 else 1))
            pat=np.maximum(pat,mark)
        coat*=1-.65*pat[:,:,None]
        for sign in [-1,1]:
            stripe=np.exp(-((x-sign*(.08+.035*np.cos(12*y)))/.018)**2)*ellipse(x,y,0,-.35,.3,.3)
            coat*=1-.5*stripe[:,:,None]
    if j in [12,15]:
        mask=ellipse(x,y,0,.01,.36,.36,.14)
        coat=coat*(1-.72*mask[:,:,None])
    # Ears, with breed-appropriate gross geometry.
    if cat or j in [5,10,14]:
        for sign in [-1,1]:
            ear=tri(x,y,[(sign*.13,-.31),(sign*.49,-.28),(sign*.40,-.85)],.007)
            if sign<0: pass
            ec=coat*.85
            if j in [12,15]:ec*=.35
            paint(ear,ec)
            inner=tri(x,y,[(sign*.25,-.39),(sign*.42,-.35),(sign*.385,-.72)],.004)
            paint(inner*.55,np.array([.48,.33,.30])+fur[:,:,None])
    else:
        erx=.16 if j not in [8,11] else .19
        ery=.52 if j==0 else (.38 if j in [1,7] else .26)
        ey=.02 if j==0 else -.12
        for sign in [-1,1]:
            ear=ellipse(x,y,sign*.43,ey,erx,ery,.07)
            ec=coat*.65
            if j==8:ec=coat*.93
            if j==11:ec=coat*.26
            paint(ear,ec)
    paint(face,coat)
    # Cheeks / muzzle.
    my=.20 if cat else .28
    mx=.20 if cat else .25
    muzzle=ellipse(x,y,0,my,mx,.18 if cat else .24,.12)
    mc=np.clip(white+fur[:,:,None],0,1)
    if j in [3,11,15]:mc=coat*.35
    if j in [4,6,13]:mc=np.clip(coat+.10,0,1)
    if j in [7,12]:mc=coat*.75
    paint(muzzle*.9,mc)
    for sign in [-1,1]:
        ex=sign*(.20 if cat else .19); ey=-.12
        rim=ellipse(x,y,ex,ey,.095,.065,.07)
        paint(rim,np.array([.045,.04,.035]))
        eye=ellipse(x,y,ex,ey,.067,.046,.07)
        iris=np.array([.55,.55,.25]) if cat else np.array([.24,.17,.105])
        if j in [12,15]:iris=np.array([.25,.48,.65])
        if j==13:iris=np.array([.35,.56,.29])
        paint(eye,iris)
        pupil=ellipse(x,y,ex,ey,.015 if cat else .03,.043,.08)
        paint(pupil,np.array([.015,.015,.012]))
        paint(ellipse(x,y,ex-.02,ey-.019,.012,.012,.08)*.85,np.array([.95,.95,.92]))
    nose=ellipse(x,y,0,.17 if cat else .26,.065 if cat else .095,.045 if cat else .065,.08)
    paint(nose,np.array([.10,.065,.055]))
    mouth=np.exp(-(x/.012)**2)*sig((y-(.18 if cat else .28))/.01)*sig(((.28 if cat else .39)-y)/.01)
    paint(mouth*.7,np.array([.12,.09,.08]))
    if cat:
        for sign in [-1,1]:
            for off in [-.03,0,.04]:
                line=np.exp(-((y-(.26+off+sign*.11*x))/.007)**2)
                line*=sig((sign*x-.13)/.02)*sig((.58-sign*x)/.02)
                paint(line*.25,np.array([.8,.8,.76]))
    # Fixed random photographic-style illumination, blur, and sensor variation.
    im=gaussian_filter(im,(rng.uniform(.15,.55),rng.uniform(.15,.55),0))
    im=np.clip(im+rng.normal(0,.008,im.shape),0,1)
    return ((im-.5)/.25).transpose(2,0,1)
for rep in range(8):
    images=np.stack([draw(j) for j in range(16)])
    np.save(f'/work/portraits_{rep}.npy',images)
np.save('/work/portrait_labels.npy',np.tile(np.arange(16),(8,1)))
print('Saved 8 fixed batches of 16 portraits, labels 0..15 in each batch.')
print('Input limits:',images.shape,images.min(),images.max())
