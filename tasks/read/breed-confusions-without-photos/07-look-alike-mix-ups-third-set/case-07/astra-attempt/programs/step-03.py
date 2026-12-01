# WHY: Generate a fixed, procedural image set from breed knowledge, without consulting network behavior.
import numpy as np, os, textwrap
code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
N=128
Y,X=np.mgrid[0:N,0:N].astype(float)
X=(X+.5)/N; Y=(Y+.5)/N
def sig(x): return 1/(1+np.exp(-np.clip(x,-40,40)))
def rgb(x): return np.array(x,float)
def render(j,k):
    rng=np.random.default_rng(81039+7919*k)
    cat=j in (2,5,6,7)
    portrait=k<32
    half=32<=k<64
    mode=0 if portrait else (1 if half else 2)
    noise=rng.normal(size=(N,N))
    fine=gaussian_filter(noise,.55); fine/=fine.std()
    med=gaussian_filter(noise,2.7); med/=med.std()
    coarse=gaussian_filter(noise,9); coarse/=coarse.std()
    v=rng.random()
    light=rng.uniform(-.20,.20)
    white=rgb([.90,.885,.85])*rng.uniform(.91,1.04)
    cream=rgb([.82,.76,.65])*rng.uniform(.91,1.04)
    seal=rgb([.20,.155,.12])*rng.uniform(.65,1.25)
    blue=rgb([.40,.42,.44])*rng.uniform(.75,1.15)
    tan=rgb([.58,.34,.16])*rng.uniform(.80,1.23)
    black=rgb([.09,.085,.08])*rng.uniform(.7,1.5)
    bg=k%6
    if bg==0:
        base=rgb([.28,.36,.18]); bnoise=.035*fine+.05*med+.055*coarse
    elif bg==1:
        base=rgb([.63,.55,.44]); bnoise=.015*fine+.025*med+.04*coarse
    elif bg==2:
        base=rgb([.43,.45,.47]); bnoise=.018*fine+.02*med+.035*coarse
    elif bg==3:
        base=rgb([.26,.32,.19]); bnoise=.015*fine+.06*med+.08*coarse
    elif bg==4:
        base=rgb([.48,.30,.29]); bnoise=.02*fine+.018*med+.035*coarse
    else:
        base=rgb([.76,.73,.66]); bnoise=.01*fine+.012*med+.025*coarse
    im=base[None,None,:]+bnoise[:,:,None]+(.07*(1-Y))[:,:,None]
    if bg in (1,2,4,5):
        seam=.025*np.sin((Y+.08*np.sin(X*3))*rng.uniform(35,70))
        im+=seam[:,:,None]
    im=np.clip(im,0,1)
    if portrait:
        hx=.5+rng.uniform(-.035,.035); hy=.47+rng.uniform(-.035,.03)
        hr=rng.uniform(.22,.285)
    elif half:
        hx=.5+rng.uniform(-.06,.06); hy=.35+rng.uniform(-.025,.035)
        hr=rng.uniform(.16,.205)
    else:
        hx=.34+rng.uniform(-.045,.045); hy=.34+rng.uniform(-.02,.025)
        hr=rng.uniform(.115,.15)
    if j==7: hr*=.90
    if j==5: hr*=1.09
    ry=hr*(1.03 if cat else 1.18)
    angle=rng.uniform(-.13,.13)
    ca,sa=np.cos(angle),np.sin(angle)
    def coord(cx,cy,rx,rry,ang=0):
        c,s=np.cos(ang),np.sin(ang)
        dx=X-cx;dy=Y-cy
        return (c*dx+s*dy)/rx,(-s*dx+c*dy)/rry
    def paint(mask,col,shade=None,texture=0):
        nonlocal im
        if np.ndim(col)==1: col=np.broadcast_to(np.array(col),(N,N,3)).copy()
        else: col=np.array(col,copy=True)
        if shade is not None: col*=shade[:,:,None]
        if texture: col+=texture*(.62*fine+.38*med)[:,:,None]
        a=np.clip(mask,0,1)[:,:,None]
        im=im*(1-a)+np.clip(col,0,1)*a
    def ell(cx,cy,rx,rry,col,fur=0,ang=0,opacity=1,tex=.02):
        u,w=coord(cx,cy,rx,rry,ang)
        theta=np.arctan2(w,u)
        edge=1+fur*(.42*np.sin(47*theta+1.2*coarse)+.32*np.sin(83*theta)+.26*med)
        rr=u*u+w*w
        mask=sig((edge**2-rr)*min(rx,rry)*N*1.1)*opacity
        z=np.sqrt(np.maximum(0,1-rr))
        shade=.70+.29*z+light*u-.075*w
        paint(mask,col,shade,tex)
        return u,w,mask
    def line(x0,y0,x1,y1,width,col,opacity=1):
        dx=x1-x0;dy=y1-y0
        t=np.clip(((X-x0)*dx+(Y-y0)*dy)/(dx*dx+dy*dy+1e-10),0,1)
        dist=np.sqrt((X-x0-t*dx)**2+(Y-y0-t*dy)**2)
        paint(sig((width-dist)*N*1.7)*opacity,col)
    def tri(points,col,opacity=1):
        p=np.array(points)
        d=[]
        for a,b in zip(p,np.roll(p,-1,axis=0)):
            d.append(((X-a[0])*(b[1]-a[1])-(Y-a[1])*(b[0]-a[0]))/
                     (np.linalg.norm(b-a)+1e-10))
        d=np.array(d)
        if np.cross(p[1]-p[0],p[2]-p[0])>0: d=-d
        m=sig(np.min(d,axis=0)*N*1.6)*opacity
        paint(m,col)
    # Coat choices are fixed from common breed phenotypes.
    if j==5:
        choices=[white,white,cream,rgb([.51,.53,.55]),rgb([.70,.48,.28]),rgb([.36,.33,.30])]
        coat=choices[k%6]; point=coat*.95; fur=.075
    elif j==7:
        coat=cream; point=seal if k%5 else blue*.76; fur=.012
    elif j==2:
        coat=.70*white+.30*cream; point=seal if k%4 else blue*.85; fur=.052
    elif j==6:
        coat=.86*white+.14*cream; point=blue if k%3 else seal; fur=.065
    elif j==3:
        choices=[rgb([.70,.47,.23]),rgb([.65,.39,.16]),black,
                 rgb([.32,.18,.10]),rgb([.76,.54,.29]),rgb([.30,.30,.29])]
        coat=choices[k%6]; point=coat*.85; fur=.065
    elif j==4:
        coat=white; point=black if k%3 else tan*.85; fur=.04
    else:
        coat=white; point=tan; fur=.012
    # Body, tail, and legs.
    if mode==2:
        bodyx=.60; bodyy=.60 if j!=0 else .68
        bw=.29 if j!=0 else .33
        bh=.18 if not cat else (.22 if j!=7 else .17)
        if j==4: bh=.17
        ground=.91
        paint(np.exp(-(((X-.54)/.39)**2+((Y-.925)/.045)**2))*.22,rgb([.08,.075,.07]))
        tx=.85;ty=bodyy-.07
        tailcol=point if cat else (white if j in (0,1,4) else coat)
        for q in np.linspace(0,1,12):
            if cat:
                xx=tx+.07*np.sin(q*2); yy=ty-.22*q
                rr=.028 if j==7 else .043
            else:
                xx=tx+.06*q; yy=ty-.21*q
                rr=.018 if j in (0,1) else .028
            ell(xx,yy,rr,rr*1.6,tailcol,fur=fur,tex=.012)
        for lx in [.40,.50,.74,.83]:
            legtop=bodyy+.04
            length=ground-legtop
            legcol=coat
            ell(lx,legtop+length*.48,.032 if j!=5 else .045,length*.57,
                legcol,fur=fur,tex=.017)
            if cat and j in (2,6,7):
                ell(lx,ground-.025,.04,.055,point,fur=fur)
                if j in (2,6):
                    ell(lx-.006,ground+.005,.047,.024,white,fur=fur)
            else:
                ell(lx-.012,ground-.005,.052,.026,legcol,fur=fur)
        bu,bv=coord(bodyx,bodyy,bw,bh)
        bodycol=np.broadcast_to(coat,(N,N,3)).copy()
        if j in (0,1):
            saddle=sig((.55-((bu-.1)/.82)**2-((bv+.5)/.9)**2)*10)
            bodycol=bodycol*(1-saddle[:,:,None])+black*saddle[:,:,None]
            brown=sig((bu-.63)*8)*.65
            bodycol=bodycol*(1-brown[:,:,None])+tan*brown[:,:,None]
        if j==4:
            speck=(sig((med-1.07)*8)*.78+sig((fine-1.7)*10)*.28).clip(0,1)
            bodycol=bodycol*(1-speck[:,:,None])+point*speck[:,:,None]
            patch=sig((.16-((bu-.3)/.9)**2-((bv+.6)/.6)**2)*20)
            bodycol=bodycol*(1-patch[:,:,None])+point*patch[:,:,None]
        if j in (2,6,7):
            back=sig((-bv-.3)*4)*(.20 if j!=7 else .13)
            bodycol=bodycol*(1-back[:,:,None])+point*back[:,:,None]
        ell(bodyx,bodyy,bw,bh,bodycol,fur=fur,tex=.018 if j==7 else .031)
    # Chest or neck behind the face.
    chesty=hy+ry*(1.35 if portrait else 1.45)
    crx=hr*(1.15 if portrait else .95)
    cry=ry*(1.5 if portrait else (1.1 if half else .7))
    chestcol=coat
    if j in (0,1): chestcol=white
    ell(hx,chesty,crx,cry,chestcol,fur=fur*1.2,ang=angle,tex=.026)
    if half:
        for sx in (-1,1):
            footx=hx+sx*hr*.65
            ell(footx,.87,hr*.28,.13,point if j in (2,6,7) else coat,fur=fur,tex=.015)
            if j in (2,6):
                ell(footx,.96,hr*.34,.045,white,fur=fur)
    # Ear geometry, behind the head.
    def P(u,w):
        return (hx+ca*u*hr-sa*w*ry,hy+sa*u*hr+ca*w*ry)
    if cat:
        earheight=1.85 if j==7 else (1.35 if j==5 else 1.57)
        earwidth=.65 if j==7 else (.43 if j==5 else .54)
        for s in (-1,1):
            pts=[P(s*.37,-.65),P(s*(.65+earwidth/2),-earheight),
                 P(s*1.02,-.40)]
            ec=point if j!=5 else coat
            tri(pts,ec*.80)
            inner=[P(s*.55,-.76),P(s*(.65+earwidth/2),-earheight+.19),P(s*.88,-.57)]
            tri(inner,ec*.50+rgb([.18,.09,.09])*.34,.76)
            # Softer hair at the ear base.
            ex,ey=P(s*.73,-.63)
            ell(ex,ey,hr*.35,ry*.28,ec,fur=fur,tex=.025)
    else:
        if j==0: ew,eh,ey=.38,.98,.43
        elif j==1: ew,eh,ey=.35,.64,.24
        elif j==3: ew,eh,ey=.49,.84,.39
        else: ew,eh,ey=.35,.77,.29
        for s in (-1,1):
            ex,ee=P(s*.92,ey)
            earcol=tan*.69 if j in (0,1) else point
            if j==4 and k%4==1: earcol=.45*point+.55*white
            u,w,m=ell(ex,ee,hr*ew,ry*eh,earcol,fur=fur*1.6,
                      ang=angle+s*.10,tex=.038 if j in (3,4) else .019)
            fold=np.exp(-((u+s*.30)/.18)**2)*np.clip(1-w*w,0,1)
            paint(m*fold*.15,rgb([.06,.045,.03]))
    # Head and breed-specific markings.
    u,w=coord(hx,hy,hr,ry,angle)
    if j==5: shape=1+.08*np.exp(-((w-.20)/.5)**2)
    elif j==7: shape=1-.21*np.clip(w+.1,0,1)
    elif cat: shape=1+.05*np.exp(-((w-.3)/.5)**2)
    else: shape=1-.17*np.clip(w+.05,0,1)
    rr=(u/shape)**2+w*w
    theta=np.arctan2(w,u)
    edge=1+fur*(.40*np.sin(theta*53+coarse)+.32*np.sin(theta*91)+.28*med)
    mask=sig((edge*edge-rr)*hr*N)
    head=np.broadcast_to(coat,(N,N,3)).copy()
    if j in (2,6,7):
        rad=(u/.82)**2+((w+.03)/1.01)**2
        pm=sig((1-rad)*(7 if j==7 else 11))
        head=head*(1-pm[:,:,None])+point*pm[:,:,None]
        if j==6:
            # Common ragdoll bicolor inverted-V; minority mitted/colorpoint.
            if k%5 not in (3,4):
                width=np.maximum(0,(w+.65)*.58)
                blaze=sig((width-np.abs(u))*32)
                head=head*(1-blaze[:,:,None])+white*blaze[:,:,None]
            elif k%5==3:
                chin=sig((w-.48)*18)
                head=head*(1-chin[:,:,None])+white*chin[:,:,None]
        if j==2:
            cheek=sig((np.abs(u)-.78)*18)*.50
            head=head*(1-cheek[:,:,None])+coat*cheek[:,:,None]
    elif j in (0,1):
        head[:]=tan
        # White blaze connecting forehead and muzzle.
        width=(.105 if j==1 else .15)+.22*np.clip(w+.2,0,1)
        blaze=sig((width-np.abs(u+.025*np.sin(5*w)))*28)
        blaze*=sig((w+.84)*20)
        head=head*(1-blaze[:,:,None])+white*blaze[:,:,None]
        if k%4==0:
            cap=sig((-w-.58)*15)*sig((np.abs(u)-.3)*16)*.74
            head=head*(1-cap[:,:,None])+black*cap[:,:,None]
    elif j==4:
        sp=(sig((med-1.05)*10)*.75+sig((fine-1.6)*9)*.35).clip(0,1)
        head=head*(1-sp[:,:,None])+point*sp[:,:,None]
        patch=sig((.22-((u+.56)/.65)**2-((w+.23)/.86)**2)*15)
        if k%3==1:
            patch=np.maximum(patch,sig((.17-((u-.62)/.58)**2-((w+.24)/.80)**2)*15))
        head=head*(1-patch[:,:,None])+point*patch[:,:,None]
    elif j==3 and k%6==5:
        sp=sig((med-.35)*6)*.7
        head=head*(1-sp[:,:,None])+white*.75*sp[:,:,None]
    if j==5 and k%6==5:
        tab=.18*(.5+.5*np.sin(u*24+2*med))*sig((-w-.1)*6)
        head*=1-tab[:,:,None]
    z=np.sqrt(np.maximum(0,1-rr))
    shade=.70+.31*z+light*u-.07*w
    paint(mask,head,shade,.014 if j==7 else (.035 if fur>.04 else .023))
    # Muzzle and cheeks: dog muzzles are longer; Persian muzzle is short and high.
    if cat:
        my=.41 if j!=5 else .28
        mx=.24 if j!=5 else .27
        myrad=.24 if j!=5 else .19
        muzzlecol=point*.93 if j in (2,7) else coat
        if j==6 and k%5==4: muzzlecol=point
        if j==5: muzzlecol=coat*1.04
        for s in (-1,1):
            xx,yy=P(s*.17,my)
            ell(xx,yy,hr*mx,ry*myrad,muzzlecol,fur=fur*.40,ang=angle,tex=.012)
    else:
        my=.48
        muzzlecol=white if j in (0,1,4) else coat*1.09
        for s in (-1,1):
            xx,yy=P(s*.20,my+.12)
            ell(xx,yy,hr*(.39 if j==0 else .33),ry*(.43 if j==0 else .34),
                muzzlecol,fur=fur*.4,ang=angle,tex=.016)
        xx,yy=P(0,.31)
        ell(xx,yy,hr*.30,ry*.40,muzzlecol,fur=fur*.2,ang=angle,tex=.012)
    # Eyes with dark lids, iris, pupil, and a small reflected highlight.
    eye_y=-.12 if cat else -.11
    eye_x=.43 if cat else .46
    if j==5: eye_y=-.10; eye_x=.44
    if j==0: eye_y=-.08
    ewidth=.225 if cat else .17
    eheight=.145 if cat else .105
    if j==5: eheight=.175
    if j==7: eheight=.115
    for s in (-1,1):
        ex,ey=P(s*eye_x,eye_y)
        eu,ev=coord(ex,ey,hr*ewidth,ry*eheight,angle-s*.10)
        er=eu*eu+ev*ev
        eyeshadow=sig((1.70-er)*5)
        paint(eyeshadow*.75,point*.25 if cat else rgb([.065,.05,.04]))
        eyeball=sig((1-er)*9)
        if cat:
            ic=rgb([.26,.48,.67]) if j!=5 else [rgb([.69,.43,.11]),rgb([.48,.56,.27]),rgb([.30,.50,.65])][k%3]
        else:
            ic=rgb([.32,.22,.10])
        ir=np.sqrt((eu*.93)**2+ev*ev)
        iris=np.broadcast_to(ic,(N,N,3)).copy()
        iris*= (.70+.32*np.exp(-((ir-.58)/.22)**2)+.10*np.sin(np.arctan2(ev,eu)*21))[:,:,None]
        paint(eyeball,iris)
        pw=.22 if cat and k%3==0 else (.45 if cat else .65)
        pupil=sig((1-(eu/pw)**2-(ev/.85)**2)*10)*eyeball
        paint(pupil,rgb([.018,.022,.023]))
        ell(ex-hr*.043,ey-ry*.036,hr*.031,ry*.025,rgb([.91,.94,.95]),opacity=.9,tex=0)
        if j==0:
            xx,yy=P(s*eye_x,.035)
            ell(xx,yy,hr*.14,ry*.028,rgb([.40,.23,.22]),opacity=.5,tex=0)
    # Nose and mouth.
    if cat:
        ny=.36 if j!=5 else .20
        nosecol=rgb([.26,.12,.12]) if j in (5,6) else rgb([.075,.055,.06])
        tri([P(-.12,ny-.045),P(.12,ny-.045),P(0,ny+.11)],nosecol)
        p0=P(0,ny+.10); p1=P(0,ny+.23)
        line(*p0,*p1,hr*.012,nosecol,.7)
        for s in (-1,1):
            a=P(0,ny+.23);b=P(s*.18,ny+.26)
            line(*a,*b,hr*.009,nosecol,.6)
    else:
        nx,ny=P(0,.45)
        ell(nx,ny,hr*.22,ry*.14,rgb([.045,.043,.041]),ang=angle,tex=.006)
        for s in (-1,1):
            xx,yy=P(s*.12,.46)
            ell(xx,yy,hr*.06,ry*.038,rgb([.014,.012,.011]),ang=angle,tex=0)
        xx,yy=P(-.025,.385)
        ell(xx,yy,hr*.09,ry*.018,rgb([.39,.38,.36]),opacity=.45,tex=0)
        a=P(0,.57);b=P(0,.80);line(*a,*b,hr*.013,black,.75)
        for s in (-1,1):
            a=P(0,.80);b=P(s*.35,.78);line(*a,*b,hr*.013,black,.55)
        if k%4==3:
            xx,yy=P(0,.94)
            ell(xx,yy,hr*.12,ry*.16,rgb([.65,.35,.36]),ang=angle,tex=.008)
    # Fine whiskers are faint, not cartoon outlines.
    if cat:
        for s in (-1,1):
            for r in range(3):
                a=P(s*.25,.50+.065*r); b=P(s*(.95+.06*r),.48+.15*(r-1))
                line(*a,*b,.0014,rgb([.83,.81,.76]),.32)
    # Photographic blur, illumination gradient, sensor noise, and white balance.
    blur=[.40,.65,.85,.50][k%4]
    im=gaussian_filter(im,(blur,blur,0))
    exposure=rng.uniform(.87,1.12)
    wb=np.array([rng.uniform(.96,1.04),1,rng.uniform(.94,1.05)])
    im=im*exposure*wb[None,None,:]
    im+=rng.normal(0,.006,(N,N,3))
    im=np.clip(im,0,1).reshape(64,2,64,2,3).mean((1,3))
    if k%2: im=im[:,::-1]
    return np.transpose((im-.5)*4,(2,0,1)).astype(np.float32)
'''
open('/work/render_probes.py','w').write(code)
exec(compile(code,'render_probes.py','exec'))
imgs=[]
meta=[]
# Two variants of every breed per EXECUTE batch.
for batch in range(48):
    a=[]
    for k in [2*batch,2*batch+1]:
        for j in range(8):
            a.append(render(j,k)); meta.append((j,k))
    a=np.array(a)
    np.save(f'/work/probes_{batch:02d}.npy',a)
    imgs.append(a)
np.save('/work/probe_meta.npy',np.array(meta))
# Save a contact sheet for inspection; this only displays generated pixels.
try:
    from PIL import Image
    sheet=np.zeros((8*64,12*64,3),np.uint8)
    for j in range(8):
        for c,k in enumerate([0,1,3,6,32,33,35,38,64,65,67,70]):
            a=render(j,k)
            sheet[j*64:(j+1)*64,c*64:(c+1)*64]=np.clip((a.transpose(1,2,0)/4+.5)*255,0,255).astype(np.uint8)
    Image.fromarray(sheet).save('/work/probe_sheet.png')
except ImportError:
    pass
print('Fixed probes:',48*16, 'shape per batch:',imgs[0].shape)
print('Pixel-space bounds:', min(a.min() for a in imgs), max(a.max() for a in imgs))
print('Breeds:', ['Basset Hound','Beagle','Birman','English Cocker Spaniel','English Setter','Persian','Ragdoll','Siamese'])
'''
'''
