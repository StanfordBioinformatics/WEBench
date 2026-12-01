
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit
rng=np.random.default_rng(628451)
N=128
yy,xx=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
cat={2,3,5,9,10,14,15}
base=np.array([[.52,.29,.13],[.53,.30,.13],[.86,.81,.69],[.075,.070,.065],
[.64,.42,.23],[.53,.53,.48],[.84,.82,.76],[.36,.25,.18],
[.73,.66,.54],[.40,.32,.23],[.40,.43,.46],[.59,.32,.16],
[.10,.095,.085],[.73,.39,.16],[.81,.73,.59],[.69,.53,.46]])
earsize={0:(.28,.80),1:(.23,.43),6:(.27,.53),7:(.23,.45),8:(.29,.40),11:(.24,.40)}
def field(scale):
    z=gaussian_filter(rng.normal(size=(N,N)),scale)
    return z/(z.std()+1e-8)
def portrait(j,v):
    iscat=j in cat
    tilt=rng.uniform(-.16,.16)
    size=rng.uniform(.85,1.16) if v%4 else rng.uniform(.65,.85)
    cx=rng.uniform(-.10,.10); cy=rng.uniform(-.05,.12)
    X=((xx-cx)*np.cos(tilt)+(yy-cy)*np.sin(tilt))/size
    Y=(-(xx-cx)*np.sin(tilt)+(yy-cy)*np.cos(tilt))/size
    coarse=field(7); medium=field(1.8); fine=field(.55)
    longhair=j in {2,6,8,9,12}
    fur=gaussian_filter(rng.normal(size=(N,N)),(.55,1.8) if longhair else (.4,.7))
    fur/=fur.std()
    bg=np.array([[.28,.35,.20],[.56,.49,.39],[.67,.65,.59],[.30,.31,.32],[.75,.73,.67]])[v%5]
    im=np.clip(bg+(.055*coarse+.025*medium)[...,None],0,1)
    b=base[j].copy()*rng.uniform(.8,1.15)
    if j==8 and v%3==0: b=np.array([.16,.15,.14])
    if j==4 and v%4==0: b=np.array([.27,.23,.18])
    if j==15 and v%3==0: b=np.array([.48,.44,.43])
    height=.53 if iscat else .61
    width=.51 if iscat else .46
    if j in {11,8,12}: width=.55
    if j in {14,15,4}: width=.43
    if j==9: height=.63
    if j==0: height=.65; width=.48
    if j==7: height=.65; width=.43
    if j==11: height=.62; width=.59
    if j==3: height=.51; width=.48
    if j==4: height=.48; width=.42
    if j==14: height=.57; width=.41
    hairamp=.024 if longhair else .009
    if j==15: hairamp=.002
    if j==7: b=np.array([.25,.16,.115])*rng.uniform(.7,1.3)
    if j==3: b=np.array([.050,.048,.046])*rng.uniform(.7,1.5)
    texture=.025*coarse+.025*medium+(.038 if longhair else .018)*fur
    if j in {3,10}: texture*= [.10,.25,.50,.80][v%4]
    if j in {0,1,4,7,11,13}: texture*=.55
    if j==15:
        texture=.012*coarse+.016*np.sin(32*Y+4*np.sin(7*X))*np.exp(-((Y+.22)/.30)**2)
    def ell(cx,cy,rx,ry):
        return np.sqrt(((X-cx)/rx)**2+((Y-cy)/ry)**2)-1
    def mask(d,soft=.018,hairy=False):
        return expit(-(d-(hairamp*fur if hairy else 0))/soft)
    def layer(alpha,col):
        nonlocal im
        im=im*(1-alpha[...,None])+np.asarray(col)*alpha[...,None]
    def shade(col,cx,cy,rx,ry,tex=1):
        rad=((X-cx)/rx)**2+((Y-cy)/ry)**2
        light=.74+.26*np.sqrt(np.clip(1-rad,0,1))-.10*(X-cx)/rx-.045*(Y-cy)/ry
        return np.clip(col*light[...,None]+tex*texture[...,None],.005,.99)
    body=shade(b,0,.80,.80,.85)
    if j in {0,1,2,6,7,11,13,14}:
        chest=np.exp(-(X/.32)**2-((Y-.90)/.70)**2)
        body=body*(1-.7*chest[...,None])+.9*.7*chest[...,None]
    if j==7:
        body=np.broadcast_to(np.array([.78,.76,.70]),body.shape).copy()
        spots=expit(4*(field(1.3)-.6))
        body=body*(1-spots[...,None])+b*spots[...,None]
        body+=texture[...,None]
    layer(mask(ell(0,.93,.72,.70),hairy=True),body)
    for s in [-1,1]:
        if j in earsize:
            ew,eh=earsize[j]; ecx=s*(width+.025); ecy=.09
            earcol=b*(.42 if j in {0,1,7,11} else .74)
            layer(mask(ell(ecx,ecy,ew,eh),hairy=longhair),shade(earcol,ecx,ecy,ew,eh))
        else:
            tipx=s*(.47 if j not in {4,15} else .57)
            tipy=-.92 if j in {4,9,15} else -.78
            p0,p1,p2=np.array([[s*.17,-.34],[s*.58,-.28],[tipx,tipy]])
            den=(p1[1]-p2[1])*(p0[0]-p2[0])+(p2[0]-p1[0])*(p0[1]-p2[1])
            a=((p1[1]-p2[1])*(X-p2[0])+(p2[0]-p1[0])*(Y-p2[1]))/den
            c=((p2[1]-p0[1])*(X-p2[0])+(p0[0]-p2[0])*(Y-p2[1]))/den
            tri=np.minimum.reduce([a,c,1-a-c])
            ecolor=b*(.50 if j in {2,14} else .77)
            layer(expit((tri+hairamp*fur)/.020),np.clip(ecolor+texture[...,None],0,1))
            pink=np.array([.52,.32,.30]) if j not in {3,12} else np.array([.22,.15,.15])
            layer(expit((tri-.15)/.025)*.72,pink+texture[...,None]*.4)
    face=shade(b,0,0,width,height)
    if j in {2,14}:
        dark=np.exp(-((X/(.35 if j==2 else .38))**4+((Y-.08)/.39)**4))
        face*=1-.78*dark[...,None]
    if j in {0,1,11}:
        blaze=np.exp(-(X/(.11 if j!=11 else .15))**4)
        muzzle=np.exp(-((X/.36)**4+((Y-.35)/.25)**4))
        white=np.maximum(blaze*.9,muzzle)
        face=face*(1-white[...,None])+shade(np.array([.88,.85,.77]),0,.1,width,height)*white[...,None]
        eyes=np.maximum(np.exp(-((X-.26)/.20)**4-((Y+.03)/.20)**4),np.exp(-((X+.26)/.20)**4-((Y+.03)/.20)**4))
        face*=1-(.55 if j==11 else .32)*eyes[...,None]
    if j==7 and v%4==0:
        blaze=np.exp(-(X/.085)**4)*.85
        face=face*(1-blaze[...,None])+.85*blaze[...,None]
    if j==6: face*=1-.83*expit(3*(field(1.6)-1.0))[...,None]
    if j in {5,9}:
        pat=expit(4*(field(1.4)-.65)) if j==5 else (.5+.5*np.sin(30*X+5*np.sin(8*Y)+.7*coarse))**5
        face*=1-.65*pat[...,None]
        forehead=(.5+.5*np.cos(43*X+10*Y))**8*np.exp(-((Y+.30)/.24)**2)
        face*=1-.5*forehead[...,None]
        chin=np.exp(-((X/.27)**4+((Y-.36)/.14)**4))*.6
        face=face*(1-chin[...,None])+.75*chin[...,None]
    if j==13:
        cream=np.maximum(np.exp(-((X-.28)/.20)**2-((Y-.29)/.30)**2),np.exp(-((X+.28)/.20)**2-((Y-.29)/.30)**2))
        face=face*(1-cream[...,None])+.87*cream[...,None]
    if j==8 and v%3==0:
        wh=np.exp(-((X+.1)/.16)**2)
        face=face*(1-wh[...,None])+.83*wh[...,None]
    if j in {3,10}:
        gloss=np.exp(-((X+.15)/.19)**2-((Y+.23)/.25)**2)
        face+=([.045,.09,.14,.20][v%4])*gloss[...,None]
    if j==0:
        droop=np.exp(-((abs(X)-.22)/.14)**2-((Y-.025)/.09)**2)
        face*=1-.25*droop[...,None]
        folds=.025*np.cos(45*(Y+.1)+4*np.sin(8*X))*np.exp(-((Y-.35)/.25)**2)
        face+=folds[...,None]
    layer(mask(ell(0,0,width,height),hairy=True),np.clip(face,0,1))
    ex=.235 if iscat else .215; ey=-.055 if iscat else -.065
    ew=.115 if iscat else .073; eh=.060 if iscat else .067
    if j==15: ew=.135
    if j==4: ew=.095; eh=.085
    if j==0: ey=.025; eh=.047
    if j==3: ew=.105; eh=.065
    if j==7: ew=.072; eh=.055
    eyecolor=np.array([.50,.58,.25]) if iscat else np.array([.23,.13,.065])
    if j in {2,14}: eyecolor=np.array([.24,.51,.68])
    if j==3: eyecolor=np.array([.65,.53,.14])
    for s in [-1,1]:
        exs=s*ex; eys=ey+s*rng.uniform(-.012,.012)
        layer(mask(ell(exs,eys,ew*1.18,eh*1.25),.07),[.035,.027,.022])
        layer(mask(ell(exs,eys,ew,eh),.07),eyecolor)
        ir=np.sqrt(((X-exs)/ew)**2+((Y-eys)/eh)**2)
        iris=np.clip(eyecolor[None,None,:]*(.6+.5*ir[...,None])+.025*fine[...,None],0,1)
        layer(mask(ell(exs,eys,ew*.91,eh*.90),.07),iris)
        layer(mask(ell(exs,eys,ew*(.20 if iscat else .55),eh*.85),.10),[.006,.006,.006])
        layer(mask(ell(exs-.023,eys-.020,.016,.014),.18),[.90,.94,.97])
    my=.25 if iscat else .29; mr=.20 if iscat else (.25 if j!=4 else .17)
    if j==0: my=.36; mr=.29
    if j==7: my=.37; mr=.23
    if j==11: my=.31; mr=.32
    if j==9: my=.30; mr=.24
    if j in {3,12}: muzzlecol=b*1.3
    elif j in {2,14}: muzzlecol=b*.28
    elif j==10: muzzlecol=b*1.12
    elif j==15: muzzlecol=b*1.05
    elif j==7: muzzlecol=b*1.10
    else: muzzlecol=np.maximum(b*.85,np.array([.65,.61,.54]))
    for s in [-1,1]:
        layer(mask(ell(s*mr*.40,my,mr*.70,mr*.65),.05)*.80,shade(muzzlecol,s*mr*.40,my,mr,mr,.65))
    nw=.075 if iscat else .11; ny=my-.045
    nc=np.array([.28,.14,.13]) if j in {5,9,15} else np.array([.025,.020,.018])
    layer(mask(ell(0,ny,nw,.056 if iscat else .075),.07),nc+.035*np.exp(-((X+.025)/.035)**2-((Y-ny+.02)/.018)**2)[...,None])
    mouth=np.exp(-(X/.013)**2)*expit((Y-ny-.03)/.01)*expit((my+.115-Y)/.01)
    layer(mouth*.8,[.09,.065,.055])
    if iscat:
        for s in [-1,1]:
            for k in range(3):
                lineY=my+.02+k*.035+(s*X-.1)*(-.18+.18*k)
                wh=np.exp(-((Y-lineY)/.0045)**2)*expit((s*X-.12)/.015)*expit((.65-s*X)/.025)
                layer(wh*.43,[.85,.83,.77])
    if j in {2,6,8,9,12}:
        # Wispy foreground hair/bangs, controlled identically for long-haired breeds.
        wave=.5+.5*np.cos(95*X+7*np.sin(10*Y)+2*medium)
        fringe=np.exp(-((Y+.02)/.25)**4)*np.exp(-(X/.52)**6)
        hair=fringe*wave**6*[.05,.15,.30,.45][v%4]
        layer(hair,np.clip(b+texture[...,None],0,1))
    im*=rng.uniform(.82,1.15)
    im*=np.array([rng.uniform(.93,1.07),1,rng.uniform(.91,1.08)])
    im=gaussian_filter(im,(rng.uniform(.25,.65),rng.uniform(.25,.65),0))
    im=im.reshape(64,2,64,2,3).mean((1,3))
    return ((np.clip(im,0,1)-.5)/.25).transpose(2,0,1)
