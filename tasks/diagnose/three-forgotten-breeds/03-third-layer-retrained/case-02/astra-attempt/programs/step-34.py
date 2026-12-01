# WHY: Generate fixed whole-body synthetic probes; no network calls or output-guided optimization.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(987225)
N=128; Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def noise(s):
    a=gaussian_filter(rng.normal(size=(N,N)),s);return a/(a.std()+1e-8)
def ell(cx,cy,rx,ry,ang=0,soft=.12):
    xx=(X-cx)*np.cos(ang)+(Y-cy)*np.sin(ang)
    yy=-(X-cx)*np.sin(ang)+(Y-cy)*np.cos(ang)
    return np.clip((1-(xx/rx)**2-(yy/ry)**2)/soft+.5,0,1)
def blend(im,m,c,t,amp=.02):
    return im*(1-m[:,:,None])+(np.asarray(c)+amp*t[:,:,None])*m[:,:,None]
def segment(x1,y1,x2,y2,r):
    vx=x2-x1;vy=y2-y1
    u=np.clip(((X-x1)*vx+(Y-y1)*vy)/(vx*vx+vy*vy),0,1)
    dd=np.sqrt((X-x1-u*vx)**2+(Y-y1-u*vy)**2)
    return np.clip((r-dd)/.015+.5,0,1)
base=[
(.60,.37,.17),(.60,.37,.17),(.85,.79,.65),(.055,.053,.05),
(.66,.46,.26),(.52,.53,.50),(.83,.82,.77),(.78,.76,.70),
(.76,.73,.66),(.41,.33,.25),(.34,.38,.41),(.54,.31,.15),
(.055,.052,.048),(.72,.40,.16),(.85,.78,.63),(.66,.50,.44)]
cats={2,3,5,9,10,14,15}
imgs=[]
for rep in range(8):
    for st in range(16):
        cat=st in cats; coat=np.array(base[st])
        furry=st in [2,6,8,9,11,12]
        fur=.06 if furry else (.012 if st in [3,10,14,15] else .025)
        tex=.5*noise(.7)+.3*noise(2)+.2*noise(5)
        bg=np.array([.25,.35,.18]) if rep%2==0 else np.array([.48,.41,.33])
        bg+=rng.uniform(-.08,.08,3)
        im=bg[None,None,:]+.06*noise(8)[:,:,None]+.025*noise(1)[:,:,None]
        im=blend(im,1/(1+np.exp(-(Y-.55)*20)),bg*.8,noise(2),.04)
        bodyx=rng.uniform(-.02,.06); bodyy=rng.uniform(-.06,.03)
        brx=.48 if not cat else .43
        bry=.23 if cat else (.30 if st==11 else .25)
        short=st in [0,4,8,12]
        foot=.64 if not short else .45
        if cat:foot=.61
        # Ground shadow and far legs.
        shadow=ell(.03,.72,.67,.07,0,.3)
        im=blend(im,shadow*.40,bg*.3,tex,.01)
        for lx in [-.28,.33]:
            leg=segment(lx+.06,bodyy+.10,lx+.14,foot-.02,.055 if cat else .065)
            lc=coat*.70
            if st in [0,1,6,7,11,13]:lc=np.array([.67,.65,.59])
            if st in [2,14]:lc=np.array([.19,.12,.08])
            im=blend(im,leg,lc,tex,fur)
        # Tail.
        tailcol=coat if st not in [2,14] else np.array([.18,.12,.08])
        if cat:
            tail=segment(.42,bodyy-.06,.70,bodyy-.13,.035)
            tail=np.maximum(tail,segment(.70,bodyy-.13,.80,bodyy-.43,.033))
        elif st==13:
            tail=ell(.49,bodyy-.24,.15,.18,.3,.14)*(1-ell(.48,bodyy-.25,.08,.11,.3,.12))
        else:
            tail=segment(.41,bodyy-.08,.80,bodyy-.30,.032 if not furry else .05)
        im=blend(im,tail,tailcol,tex,fur)
        body=ell(bodyx,bodyy,brx,bry,0,.20 if furry else .09)
        radial=np.sqrt(np.maximum(0,1-((Y-bodyy)/bry)**2))
        shade=.58+.45*radial+.06*X
        col=coat[None,None,:]*shade[:,:,None]
        im=blend(im,body,col,tex,fur)
        if st in [0,1,11]:
            im=blend(im,body*ell(-.03,bodyy-.14,.38,.18,0,.2),[.075,.065,.055],tex,fur)
            belly=body*np.clip((Y-bodyy)/.10,0,1)
            im=blend(im,belly,[.85,.82,.75],tex,fur)
        if st==13:
            im=blend(im,body*np.clip((Y-bodyy-.04)/.1,0,1),[.85,.82,.74],tex,fur)
        if st in [6,7]:
            speck=(noise(.8 if st==7 else 1.5)>.20).astype(float)
            speck=gaussian_filter(speck,.45)
            spotcolor=[.28,.18,.12] if st==7 else [.15,.15,.14]
            im=blend(im,body*speck*.70,spotcolor,tex,fur*.4)
            if st==7:
                for px,py,rr in [(.25,-.11,.15),(-.30,.02,.11)]:
                    im=blend(im,body*ell(px,py,rr,.18,.2,.18),[.28,.17,.11],tex,fur)
        if st==5:
            dots=gaussian_filter((noise(2)>1.2).astype(float),.5)
            im=blend(im,body*dots,[.10,.11,.10],tex,.01)
        if st==9:
            strips=gaussian_filter((np.sin(38*X+3*noise(6))>.55).astype(float),.6)
            im=blend(im,body*strips*.7,coat*.35,tex,fur)
        if st==8:
            im=blend(im,body*ell(.25,bodyy,.20,.26,.4,.35),[.30,.29,.26],tex,fur)
        # Near legs and feet.
        for lx in [-.31,.34]:
            lg=segment(lx,bodyy+.10,lx-.02,foot,.055 if cat else (.085 if st==11 else .065))
            lc=coat
            if st in [0,1,6,7,11,13]:lc=np.array([.83,.80,.73])
            if st in [2,14]:lc=np.array([.20,.12,.08])
            im=blend(im,lg,lc,tex,fur)
            im=blend(im,ell(lx-.06,foot,.10,.05,0,.16),lc,tex,fur)
        # Neck and head in three-quarter side view.
        hx=-.46; hy=bodyy-.25
        hrx=.19 if cat else .22
        hry=.20 if cat else .23
        if st in [4,8,12]:hrx*=.9;hry*=.9
        hc=coat
        if st==7:hc=np.array([.27,.15,.09])
        if st==6:hc=np.array([.24,.22,.18])
        if st in [2,14]:hc=np.array([.19,.12,.08])
        neck=ell(-.32,bodyy-.12,.18,.28,-.3,.15)
        im=blend(im,neck,hc,tex,fur)
        head=ell(hx,hy,hrx,hry,-.2,.18 if furry else .08)
        hshade=.70+.30*np.sqrt(np.maximum(0,1-((X-hx)/hrx)**2-((Y-hy)/hry)**2))
        im=blend(im,head,hc[None,None,:]*hshade[:,:,None],tex,fur)
        # Ears.
        upright=cat or st in [4,12,13]
        if upright:
            for ex in [hx-.06,hx+.09]:
                tip=hy-hry-.14
                width=.012+.5*(Y-tip)
                ear=np.clip((Y-tip)/.02,0,1)*np.clip((hy-.03-Y)/.02,0,1)
                ear*=np.clip((width-np.abs(X-ex))/.02,0,1)
                im=blend(im,ear,hc*.8,tex,fur)
        else:
            er=.29 if st==0 else .20
            ear=ell(hx+.095,hy+.06,.085,er,.13,.15)
            im=blend(im,ear,hc*.65,tex,fur)
        # Muzzle and markings.
        mx=hx-.13;my=hy+.08
        mc=hc
        if st in [0,1,6,11,13]:mc=np.array([.83,.80,.73])
        muzzle=ell(mx,my,.14 if not cat else .085,.085 if not cat else .06,0,.12)
        im=blend(im,muzzle,mc,tex,fur*.6)
        if st in [0,1,11]:
            im=blend(im,head*ell(hx-.04,hy,.04,hry,.0,.2),[.84,.81,.74],tex,fur*.5)
        # Single near eye, nose, and catchlight.
        ex=hx-.075;ey=hy-.04
        im=blend(im,ell(ex,ey,.035,.024,-.15,.12),[.04,.03,.025],tex,0)
        iris=([.29,.49,.64] if st in [2,14] else [.40,.43,.20]) if cat else [.15,.09,.05]
        im=blend(im,ell(ex,ey,.023,.018,-.1,.10),iris,tex,0)
        im=blend(im,ell(ex-.006,ey,.007,.017,0,.1),[.005,.005,.005],tex,0)
        im=blend(im,ell(ex-.008,ey-.007,.005,.005),[.90,.89,.82],tex,0)
        im=blend(im,ell(mx-.11 if not cat else mx-.06,my-.01,.028,.022),[.045,.03,.025],tex,0)
        if cat:
            for dy in [-.03,.015,.05]:
                whisk=segment(mx-.03,my+.025,mx-.21,my+dy,.0025)
                im=blend(im,whisk*.35,[.82,.80,.73],tex,0)
        im*=rng.uniform(.88,1.12)
        im+=rng.normal(0,.008,im.shape)
        im=gaussian_filter(im,(.6,.6,0)).reshape(64,2,64,2,3).mean((1,3))
        if rep%2:im=im[:,::-1]
        imgs.append(np.clip(im,0,1))
a=np.array(imgs,dtype=np.float32).transpose(0,3,1,2)*4-2
np.save("/work/body_probes.npy",a)
for k in range(8):np.save(f"/work/body_{k}.npy",a[16*k:16*(k+1)])
print("Fixed whole-body bank:",a.shape)
