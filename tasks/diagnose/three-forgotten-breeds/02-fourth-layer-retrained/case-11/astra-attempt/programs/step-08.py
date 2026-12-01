# WHY: Build a fixed, non-adaptive synthetic diagnostic panel; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter
from pathlib import Path
Path("/work/probes").mkdir(exist_ok=True)
H=128
yy,xx=np.mgrid[0:H,0:H]/H
brown=np.array([.54,.32,.15]); tan=np.array([.70,.48,.25])
white=np.array([.87,.84,.78]); black=np.array([.085,.08,.075])
grey=np.array([.40,.42,.43]); orange=np.array([.74,.38,.14])
basecols=[tan,white,tan,tan,black,brown,white,white,white,white,grey,grey,grey,white,black,orange]
cats={0,3,4,11,12}; pointed=cats|{10,13,14,15}
longfur={5,7,8,10,11,13,14}
def ellipse(cx,cy,rx,ry):
    return ((xx-cx)/rx)**2+((yy-cy)/ry)**2
def tri(ax,ay,bx,by,cx,cy):
    d1=(xx-bx)*(ay-by)-(ax-bx)*(yy-by)
    d2=(xx-cx)*(by-cy)-(bx-cx)*(yy-cy)
    d3=(xx-ax)*(cy-ay)-(cx-ax)*(yy-ay)
    return ((d1>=0)&(d2>=0)&(d3>=0))|((d1<=0)&(d2<=0)&(d3<=0))
def render(j,v):
    rng=np.random.default_rng(84913+v*271)
    ns=[gaussian_filter(rng.normal(size=(H,H)),s) for s in [.6,1.6,4,12]]
    ns=[a/(a.std()+1e-6) for a in ns]
    texture=.022*ns[0]+.035*ns[1]+.035*ns[2]
    bgcol=np.array([[.28,.35,.17],[.43,.34,.25],[.51,.53,.52],[.31,.38,.42]])[v%4]
    bg=bgcol+ns[3][...,None]*np.array([.08,.075,.06])+ns[2][...,None]*.025
    img=np.clip(bg,0,1)
    cx=.5+rng.uniform(-.06,.06); cy=.47+rng.uniform(-.05,.05)
    rx=rng.uniform(.20,.27); ry=rx*rng.uniform(1.05,1.30)
    if j in cats: ry*=.91
    if j==14: ry*=1.11; rx*=.88
    if j==2:ry*=1.13;rx*=.9
    coat=np.broadcast_to(basecols[j],(H,H,3)).copy()
    # Coat markings independent of any network response.
    if j in [0,3,11]:
        stripe=np.sin(42*(xx-cx)+5*ns[2]+4*(yy-cy))
        mark=np.clip((stripe-.3)/.7,0,1)
        if j==3:
            spots=np.sin(52*xx+2*ns[2])*np.cos(48*yy+2*ns[3])
            mark=np.clip((spots-.2)*2,0,1)
        coat*=1-(.35 if j!=0 else .15)*mark[...,None]
    if j in [1,2,6,8,9,10]:
        if j in [1,8]:
            patch=(ns[3]+1.1*(xx-cx)>.15)
            coat=np.where(patch[...,None],brown,coat)
        if j==2:
            coat=np.where((np.abs(xx-cx)<rx*.30)[...,None],white,coat)
        if j==6:
            mark=(ns[0]+.5*ns[2]>1.35)
            coat=np.where(mark[...,None],black,coat)
        if j==9:
            patch=(np.abs(xx-cx)>rx*.27)&(yy<cy+.09)
            coat=np.where(patch[...,None],black,coat)
        if j==10:
            mask=np.exp(-((yy-(cy-.025))/(ry*.38))**2)
            coat*=1-.5*mask[...,None]
    if j==15:
        lower=1/(1+np.exp(-((yy-cy)/ry-.25)*14))
        coat=coat*(1-lower[...,None])+white*lower[...,None]
    if j==12: coat*=np.array([.94,1.,1.05])
    coat=np.clip(coat+texture[...,None],0,1)
    furamp=.13 if j in longfur else .04
    def paint(mask,col,blur=.5):
        nonlocal img
        a=gaussian_filter(np.clip(mask,0,1).astype(float),blur)
        img=img*(1-a[...,None])+np.asarray(col)*a[...,None]
    # Chest/body.
    body=ellipse(cx,cy+ry*1.48,rx*1.40,ry*1.52)<1+furamp*ns[1]
    paint(body,coat*.88,1)
    # Ears behind face.
    for side in [-1,1]:
        if j in pointed:
            e=tri(cx+side*rx*.32,cy-ry*.46,cx+side*rx*.97,cy-ry*1.58,
                  cx+side*rx*1.14,cy-ry*.15)
            paint(e,coat*.80,.8)
            inner=tri(cx+side*rx*.51,cy-ry*.63,cx+side*rx*.93,cy-ry*1.32,
                      cx+side*rx*.95,cy-ry*.43)
            paint(inner,coat*.58+np.array([.07,.025,.025]),1)
        else:
            ery=ry*(1.1 if j in [2,5] else .65)
            erx=rx*(.46 if j in [2,5,8] else .36)
            e=ellipse(cx+side*rx*.91,cy+ry*.1,erx,ery)<1+furamp*ns[1]
            earcol=(coat*.63 if j not in [7,6] else coat*.85)
            paint(e,earcol,1)
    # Rounded, shaded head.
    d=ellipse(cx,cy,rx,ry)
    face=d<1+furamp*ns[1]
    shade=np.clip(1-.18*((xx-cx)/rx)**2-.13*((yy-cy)/ry)**2+.04*ns[3],.55,1.07)
    paint(face,coat*shade[...,None],.9)
    # Muzzle, cheeks, and eyes.
    my=cy+ry*.39
    if j in cats: mrx,mry=rx*.39,ry*.27
    elif j in [9,1]: mrx,mry=rx*.51,ry*.29
    else:mrx,mry=rx*.45,ry*.36
    mcol=white*.80
    if j in [4,14]:mcol=basecols[j]*1.65
    if j in [5,12,10]:mcol=basecols[j]*1.16
    m=ellipse(cx,my,mrx,mry)<1
    paint(m,mcol+texture[...,None]*.5,2)
    eyeoff=rx*(.44 if j in cats else .47); ey=cy-ry*.12
    for side in [-1,1]:
        ex=cx+side*eyeoff
        paint(ellipse(ex,ey,rx*.16,ry*.095)<1,black*.55,.8)
        iriscol=np.array([.43,.47,.14]) if j in cats else np.array([.23,.14,.06])
        paint(ellipse(ex,ey,rx*.085,ry*.083)<1,iriscol,.5)
        paint(ellipse(ex,ey,rx*.035,ry*.074 if j in cats else ry*.06)<1,black*.22,.3)
        paint(ellipse(ex-rx*.025,ey-ry*.028,rx*.022,ry*.022)<1,np.array([.8,.8,.75]),.3)
    ny=my-ry*.035
    paint(ellipse(cx,ny,rx*(.11 if j in cats else .19),ry*.09)<1,black*.5,.6)
    mouth=(np.abs(yy-(my+ry*.14+.13*np.abs(xx-cx)))<.003)&(np.abs(xx-cx)<mrx*.65)
    paint(mouth,black*.75,.5)
    if j in cats and v%2==0:
        for side in [-1,1]:
            for slope in [-.17,.02,.18]:
                w=(np.abs(yy-(my+ry*.12+slope*(xx-cx)))<.0018)&((xx-cx)*side>mrx*.7)&((xx-cx)*side<rx*1.23)
                paint(w,white*.8,.45)
    img=np.clip(img*rng.uniform(.85,1.10)+rng.uniform(-.025,.025),0,1)
    img=gaussian_filter(img,(.5+v%3*.3,.5+v%3*.3,0))
    img=img.reshape(64,2,64,2,3).mean((1,3))
    return np.moveaxis((img-.5)/.25,-1,0)
panel=np.stack([[render(j,v) for j in range(16)] for v in range(16)]).astype(np.float32)
for v in range(16): np.save(f"/work/probes/portraits_{v:02d}.npy",panel[v])
np.save("/work/probes/portraits_all.npy",panel)
print("Prepared",panel.shape,"range",panel.min(),panel.max())
