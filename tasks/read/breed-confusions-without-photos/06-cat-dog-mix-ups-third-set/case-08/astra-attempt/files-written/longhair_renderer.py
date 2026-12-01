
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
N=192
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
cats={0,3,4,7}
def sig(x): return np.clip(x,0,1)
def ell(x,y,cx,cy,rx,ry,ang=0,soft=.025):
    a=np.cos(ang); b=np.sin(ang)
    xx=(x-cx)*a+(y-cy)*b; yy=-(x-cx)*b+(y-cy)*a
    return sig((1-(xx/rx)**2-(yy/ry)**2)/soft+.5)
def tri(x,y,points,soft=.012):
    p=np.asarray(points); v=[]
    d1=p[1]-p[0]; d2=p[2]-p[0]
    area=d1[0]*d2[1]-d1[1]*d2[0]
    for k in range(3):
        a=p[k]; b=p[(k+1)%3]; d=b-a
        v.append(((x-a[0])*d[1]-(y-a[1])*d[0])*(-np.sign(area))/(np.linalg.norm(d)+1e-9))
    return sig(np.minimum.reduce(v)/soft+.5)
def noise(rng,sigma):
    n=gaussian_filter(rng.normal(size=(N,N)),sigma)
    return n/(n.std()+1e-8)
def make(j,kind,rep):
    rng=np.random.default_rng(674029+100*kind+rep)
    n0=noise(rng,.55); n1=noise(rng,2.1); n2=noise(rng,9)
    outdoor=rep%3==0
    bg=np.array([.34,.43,.24]) if outdoor else np.array([.55,.49,.41])
    bg=bg+rng.uniform(-.12,.12,3)
    im=np.clip(bg[None,None,:]+.06*n2[:,:,None]+.025*n1[:,:,None],0,1)
    if not outdoor: im+=.045*np.sin(5*X+2*Y+rng.uniform(0,6))[:,:,None]
    scale=rng.uniform(.88,1.12); dx=rng.uniform(-.10,.10); dy=rng.uniform(-.08,.08)
    x=(X-dx)/scale; y=(Y-dy)/scale
    if rep%2: x=-x
    shade=np.clip(.94-.10*x-.09*y+.025*n2,.65,1.16)
    grain=.015*n0+.021*n1+.012*n2
    hair=gaussian_filter(rng.normal(size=(N,N)),(1.4,.4))
    grain+=.022*hair/(hair.std()+1e-8)
    if j==0: base=np.array([.56,.35,.18])
    elif j==3: base=np.array([.65,.48,.28])
    elif j==4: base=np.array([.58,.58,.55])
    elif j==7: base=np.array([.44,.40,.33]) if rep%3 else np.array([.52,.52,.49])
    elif j in [1,2]: base=np.array([.58,.34,.16])
    elif j==5:
        base=[np.array([.12,.105,.09]),np.array([.65,.43,.20]),
              np.array([.21,.15,.11]),np.array([.70,.51,.28])][rep%4]
    else: base=np.array([.84,.83,.78])

    palettes={
      0:[[.58,.29,.12],[.65,.31,.12],[.54,.28,.13],[.72,.38,.16],
         [.48,.29,.18],[.61,.34,.17],[.58,.32,.17],[.64,.35,.15],
         [.54,.29,.13],[.66,.37,.19],[.45,.43,.40],[.57,.29,.12],
         [.65,.32,.11],[.68,.42,.22],[.60,.32,.13],[.62,.48,.33]],
      1:[[.47,.25,.11],[.57,.32,.14],[.40,.22,.12],[.60,.34,.17]],
      2:[[.62,.34,.13],[.52,.28,.12],[.68,.40,.20],[.57,.31,.13]],
      3:[[.65,.48,.29],[.61,.44,.27],[.70,.54,.34],[.57,.47,.34],
         [.58,.47,.33],[.66,.48,.30],[.55,.46,.35],[.72,.58,.39]],
      4:[[.60,.60,.58],[.52,.53,.52],[.67,.67,.63],[.52,.44,.32]],
      5:[[.085,.075,.065],[.66,.40,.17],[.10,.09,.08],[.70,.47,.23],
         [.17,.12,.085],[.09,.085,.08],[.60,.35,.13],[.48,.30,.17]],
      6:[[.86,.85,.80],[.83,.83,.81],[.91,.89,.83],[.79,.78,.73]],
      7:[[.50,.43,.32],[.53,.50,.44],[.40,.37,.31],[.67,.41,.20],
         [.48,.48,.46],[.16,.15,.14],[.57,.44,.29],[.56,.51,.42]]
    }
    base=np.array(palettes[j][rep%len(palettes[j])])

    if j in [5,7]:
        base=np.array([[.10,.085,.075],[.51,.38,.25],[.66,.43,.21],[.22,.16,.12],
                       [.11,.10,.095],[.58,.44,.29],[.61,.38,.17],[.44,.41,.36]][rep%8])
    base=base+rng.uniform(-.02,.02,3)
    z=np.sqrt(np.clip(1-(x/.46)**2-((y+.06)/.53)**2,0,1))
    chestz=np.sqrt(np.clip(1-(x/.56)**2-((y-.8)/.68)**2,0,1))
    shade=np.clip(.60+.36*np.maximum(z,chestz)-.13*x-.04*y+.018*n2,.38,1.1)

    coat=np.broadcast_to(base,(N,N,3)).copy()+grain[:,:,None]
    if j==0: coat+=.018*np.sin(45*x+7*n1)[:,:,None]
    if j in [3,4,6]:
        spot=np.zeros((N,N)); count={3:90,4:130,6:230}[j]
        for k in range(count):
            cx,cy=rng.uniform(-1.1,1.1,2)
            rr=rng.uniform(.018,.065) if j!=6 else rng.uniform(.008,.035)
            d=((x-cx)/(rr*rng.uniform(.7,1.4)))**2+((y-cy)/rr)**2
            v=np.exp(-d*1.8)
            if j==3 and k%3: v=np.exp(-((np.sqrt(d)-.8)/.27)**2)
            spot=np.maximum(spot,v)
        coat*=1-(.65 if j!=6 else .82)*spot[:,:,None]
    if j==7:
        stripes=(.5+.5*np.sin(18*x+5*np.sin(6*y)+1.7*n2))**6
        coat*=1-.46*stripes[:,:,None]

        # Radially aligned strands around the face, with longer coherent ruff hair.
        tex=gaussian_filter(rng.normal(size=(256,256)),(.50,4.0),mode="wrap")
        tex=tex/(tex.std()+1e-8)
        theta=np.arctan2(y+.03,x)
        radius=np.sqrt(x*x+(y+.03)**2)
        grain2=map_coordinates(tex,[((theta+np.pi)/(2*np.pi)*255).ravel(),
                                    np.clip(radius/1.6*255,0,255).ravel()],
                               order=1,mode="wrap").reshape(N,N)
        coat+=.065*grain2[:,:,None]
        coat+=.025*np.maximum(grain2,0)[:,:,None]

    if j==5:
        silk=np.sin(100*x+2.5*np.sin(9*y)+n2)
        coat+=.040*silk[:,:,None]*sig((np.abs(x)-.22)/.1)[:,:,None]
    coat=np.clip(coat*shade[:,:,None],.02,.95)
    white=np.clip(np.array([.87,.85,.78])[None,None,:]*shade[:,:,None]+grain[:,:,None],.1,1)
    dark=np.clip(np.array([.075,.065,.055])[None,None,:]*shade[:,:,None]+.35*grain[:,:,None],.01,.3)
    def put(mask,color):
        nonlocal im
        im=im*(1-mask[:,:,None])+np.asarray(color)*mask[:,:,None]
    def line(x0,y0,x1,y1,width,col,alpha=1):
        vx=x1-x0;vy=y1-y0
        t=np.clip(((x-x0)*vx+(y-y0)*vy)/(vx*vx+vy*vy+1e-9),0,1)
        d=np.sqrt((x-x0-vx*t)**2+(y-y0-vy*t)**2)
        put(sig((width-d)/.008+.5)*alpha,col)
    if kind==2:
        mask=ell(x,y,0,0,.90,.82,soft=.06)
        put(mask,coat)
        if j in [1,2]:
            put(mask*ell(x,y,.23,-.23,.52,.45),dark)
            put(mask*sig((y-.25)/.15),white)
        if j==6: put(mask*ell(x,y,-.6,-.15,.19,.5),dark)
    elif kind==1:
        longhair=j in [5,6,7]
        fuzz=.017*n0+.015*n1 if longhair else .003*n0
        xx=x+fuzz; yy=y+fuzz
        body=ell(xx,yy,.10,.25,.61,.28 if j!=1 else .22)
        for lx in [-.32,-.13,.43,.61]:
            length=.28 if j==1 else .43
            put(ell(x,y,lx,.45+length*.25,.065,length*.7,-.06),coat)
            put(ell(x,y,lx-.03,.50+length*.7,.10,.045),white if j in [1,2,6] else coat)
        put(body,coat)
        if j in [1,2]:
            put(body*ell(x,y,.20,.07,.46,.24),dark)
            put(body*sig((y-.35)/.09),white)
        put(ell(xx,yy,-.43,.02,.19,.34,-.5),coat)
        put(ell(xx,yy,-.61,-.23,.22,.25),coat)
        if j in cats:
            put(tri(x,y,[(-.81,-.32),(-.81,-.69),(-.60,-.43)]),coat)
            put(tri(x,y,[(-.61,-.43),(-.43,-.66),(-.43,-.30)]),coat)
            put(ell(x,y,-.76,-.14,.14,.085),coat*.94)
            put(ell(x,y,-.877,-.15,.027,.025),[.19,.11,.10])
            line(.62,.22,.82,-.16,.055,coat)
            line(.82,-.16,.85,-.49,.045,coat)
            ex,ey=-.71,-.29
        else:
            earlen={1:.37,2:.22,5:.35,6:.30}[j]
            put(ell(xx,yy,-.45,-.11,.13,earlen,-.25),dark if j==6 else coat*.66)
            put(ell(x,y,-.81,-.12,.20,.10),white if j in [1,2,6] else coat*.85)
            put(ell(x,y,-.97,-.14,.045,.055),[.035,.03,.028])
            line(.62,.22,.88,-.14,.035,coat)
            ex,ey=-.69,-.29
        put(ell(x,y,ex,ey,.028,.024),[.02,.018,.014])
        put(ell(x,y,ex-.007,ey-.007,.007,.007),[.82,.84,.83])
    else:
        longhair=j in [5,6,7]
        fuzz=(.025*n0+.042*n1 if j==7 else .014*n0+.020*n1) if longhair else .003*n0
        xx=x+fuzz; yy=y+fuzz
        chest=ell(xx,yy,0,.85,.54 if j!=7 else .64,.61)
        put(chest,coat)
        if j in [1,2,6,7]:
            put(chest*ell(x,y,0,.78,.30,.48),white if j!=7 or rep%3==0 else np.clip(coat*1.45,0,.95))
        if j in cats:
            earheight=(.95 if j==7 else .85) if j in [0,7] else .74
            for side in [-1,1]:
                put(tri(xx,yy,[(side*.44,-.24),(side*.49,-earheight),(side*.12,-.48)]),coat*.85)
                inner=[(side*.405,-.34),(side*.455,-earheight+.10),(side*.20,-.49)]
                put(tri(x,y,inner),np.clip(coat*.50+np.array([.13,.07,.07]),0,1))

            if j==7:
                for side in [-1,1]:
                    for k in range(5):
                        line(side*(.49+.006*k),-.89,side*(.48+.014*k),-1.04+.015*k,.004,coat*.65,.8)
            head=ell(xx,yy,0,-.06,.43 if j!=7 else .48,.49 if j!=7 else .55)
            put(head,coat)
            if j in [3,4,7]:
                for side in [-1,1]:
                    for a in [0,.11,.22]:
                        line(side*(.045+a),-.49,side*(.09+a*.9),-.26,.018,dark,.65)
                    for yy0 in [.03,.13]:
                        line(side*.31,yy0,side*.41,yy0+.035,.014,dark,.6)
            for side in [-1,1]:
                ex=side*.205; ey=-.13
                put(ell(x,y,ex,ey,.116,.069,-side*.12),dark)
                eye=ell(x,y,ex,ey,.104,.048 if j==7 else .061,-side*.12)
                put(eye,np.array([.42,.49,.19]) if j in [0,4] else np.array([.60,.48,.17]))
                put(eye*ell(x,y,ex,ey,.014,.056),[.015,.018,.012])
                put(ell(x,y,ex-.025,ey-.020,.014,.011),[.85,.9,.83])
            put(ell(x,y,0,.22 if j==7 else .19,.26 if j==7 else .23,.19 if j==7 else .15),np.clip(coat*1.20+.035,0,1))
            put(ell(x,y,0,.36 if j==7 else .31,.17 if j==7 else .11,.095 if j==7 else .07),np.clip(white*.85,0,1))
            put(tri(x,y,[(-.065,.12),(.065,.12),(0,.184)]),[.27,.15,.135])
            line(0,.18,0,.24,.009,[.15,.13,.11])
            for side in [-1,1]:
                line(0,.24,side*.09,.26,.008,[.15,.13,.11])
                for a in range(3):
                    line(side*.13,.22+a*.026,side*(.48+a*.035),.13+a*.10,.0035,[.77,.74,.66],.65)
        else:
            earlen={1:.56,2:.29,5:.49,6:.40}[j]
            earx={1:.40,2:.39,5:.43,6:.42}[j]
            for side in [-1,1]:
                put(ell(xx,yy,side*earx,.15,.17,earlen,side*.14),dark if j==6 else coat*.66)
            head=ell(xx,yy,0,-.07,.35,.52)
            put(head,coat)
            if j in [1,2]:
                put(np.exp(-((x/(.065+.11*sig(y+.2)))**2)*2)*head,white)
                put(head*sig((y-.16)/.08),white)
            if j==6: put(head*ell(x,y,-.19,-.14,.22,.33),dark)
            put(ell(x,y,0,.29,.26 if j==1 else .22,.18),white if j in [1,2,6] else coat*.90)
            for side in [-1,1]:
                ex=side*.17;ey=-.10
                put(ell(x,y,ex,ey,.070,.051),dark*.7)
                put(ell(x,y,ex,ey,.041,.038),[.22,.125,.055])
                put(ell(x,y,ex,ey,.024,.030),[.012,.011,.01])
                put(ell(x,y,ex-.012,ey-.014,.010,.009),[.80,.83,.80])
                if j==1: line(ex-.06,ey+.06,ex+.06,ey+.075,.018,coat*.55)
            put(ell(x,y,0,.245,.105,.070),[.035,.03,.028])
            put(ell(x,y,-.034,.222,.032,.013),[.17,.16,.15])
            line(0,.29,0,.36,.012,[.07,.06,.05])
            for side in [-1,1]: line(0,.36,side*.15,.39,.012,[.10,.08,.07])
    rng=np.random.default_rng(74519+rep)
    im=np.clip(im*rng.uniform(.87,1.12)+rng.uniform(-.025,.025),0,1)
    im=gaussian_filter(im,(rng.uniform(.3,.85),rng.uniform(.3,.85),0))
    im=im.reshape(64,3,64,3,3).mean((1,3))
    im=np.clip(im+rng.normal(0,.006,im.shape),0,1)
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)
