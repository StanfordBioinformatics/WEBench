# WHY: Make a final fixed unlabeled probe set spanning scene-like silhouettes and broadly varied color/edge/frequency patterns, without consulting network responses.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
rng=np.random.default_rng(190374)
n=64
Y,X=np.mgrid[-1:1:64j,-1:1:64j]
def noise(sig):
    a=gaussian_filter(rng.normal(size=(n,n)),sig)
    return (a-a.mean())/(a.std()+.0001)
def col(x):return np.array(x)[:,None,None]
def ellipse(x,y,cx,cy,wx,wy,angle=0,p=2):
    u=x-cx;v=y-cy
    xx=u*np.cos(angle)+v*np.sin(angle); yy=v*np.cos(angle)-u*np.sin(angle)
    return 1-(np.abs(xx/wx)**p+np.abs(yy/wy)**p)**(1./p)
def seg(x,y,x0,y0,x1,y1,w0,w1):
    t=np.clip(((x-x0)*(x1-x0)+(y-y0)*(y1-y0))/((x1-x0)**2+(y1-y0)**2+1.e-8),0,1)
    return 1-np.hypot(x-x0-t*(x1-x0),y-y0-t*(y1-y0))/(w0*(1-t)+w1*t)
def mix(im,color,alpha):return (1-alpha)*im+alpha*color
def soft(d,k):return np.clip(.5+k*d,0,1)
palette=[[.96,.94,.90],[.80,.73,.65],[.72,.51,.30],[.51,.32,.19],[.24,.21,.18],[.12,.11,.105],[.48,.48,.48],[.85,.77,.58]]
def scene(i,k):
    # Background: field, sky and vegetation, furniture, or patterned floor
    back=[[[.36,.48,.18],[.28,.36,.15],[.68,.76,.78]],
          [[.48,.40,.32],[.67,.59,.48],[.75,.73,.66]],
          [[.42,.44,.46],[.55,.51,.46],[.70,.75,.79]],
          [[.70,.68,.61],[.65,.58,.55],[.81,.77,.67]]][(i+k)%4]
    tex=noise(2.8)*.09+noise(.6)*.05
    bg=col(back[0])+tex
    horizon=rng.uniform(-.55,.1)
    al=soft(horizon-Y+.07*noise(4),4)
    bg=mix(bg,col(back[2])+.075*noise(5),al)
    for _ in range(8):
        # random environmental edges, mostly in background
        cx,cy=rng.uniform(-1.2,1.2,2)
        a=ellipse(X,Y,cx,cy,rng.uniform(.05,.52),rng.uniform(.10,.7),rng.uniform(-.8,.8),rng.choice([2,4,8]))
        bg=mix(bg,.7*col(back[1])+.3*col(rng.uniform(.08,.85,3))+tex,soft(a,7)*rng.uniform(.25,.8))
    # animal-like profile: variable crop, legs, tail, shoulder, neck and angled head
    z=rng.uniform(.63,1.5); flip=rng.choice([-1,1]);dx,dy=rng.uniform(-.27,.27,2)
    x=(X-dx)*flip/z; y=(Y-dy)/z
    typ=(i+k)%4
    shag=typ>=2
    chest=ellipse(x,y,.10,.04,.64,.32 if typ!=1 else .26,-.12,2.4)
    body=chest
    for j,pos in enumerate([-.33,-.17,.33,.45]):
        extra=rng.uniform(-.12,.1)
        w=.076 if shag else .054
        dy0=rng.uniform(.55,.73)
        leg=np.maximum(seg(x,y,pos,.14,pos+extra,.40,w*1.45,w),seg(x,y,pos+extra,.4,pos+extra*1.7,dy0,w,w*.82))
        leg=np.maximum(leg,ellipse(x,y,pos+extra*1.7+.026,dy0,w*1.23,w*.63))
        body=np.maximum(body,leg)
    body=np.maximum(body,ellipse(x,y,.40,-.14,.28,.42,.25))
    ax=-.42;ay=.025
    for q in range(4):
        bx=ax-.11; by=ay-(.035+.038*q if shag else .085-.022*q)
        body=np.maximum(body,seg(x,y,ax,ay,bx,by,.082-.015*q+(shag*.05),.068-.012*q+(shag*.04)))
        ax,ay=bx,by
    hx=.40+rng.uniform(-.13,.08);hy=-.49+rng.uniform(-.10,.10)
    head=ellipse(x,y,hx,hy,.28,.295,0,2.7 if typ==0 else 2)
    if typ in (0,2):
        ear=ellipse(x,y,hx-.18,hy+.015,.112,.18,-.30)
    else:
        ear=seg(x,y,hx-.14,hy-.11,hx-.22,hy-.39,.116,.014)
    body=np.maximum.reduce([head,ear,body])
    sx=hx+.19; sy=hy+.085; sw=.17 if typ<2 else .20
    snout=ellipse(x,y,sx,sy,sw,.127,-.05,2.8)
    body=np.maximum(body,snout)
    fg=col(palette[(i+2*k)%8])
    tex1=.050*noise(.4)+.060*noise((1.5,.5))+.045*noise(3)+(.098*noise((2.8,.6)) if shag else 0)
    fur=fg*(.85+tex1+.12*noise(7))+.25*tex1
    # large coat patches, blaze, brindle, saddle, or nearly solid
    pat=(i*3+k)%5
    if pat in [1,3]:
        bpat=soft(noise(4+.5*k)-.5,2)
        fg2=col(palette[rng.choice([0,2,3,4,5])])
        fur=mix(fur,fg2*(.86+tex1),bpat)
    elif pat==2:
        an=rng.uniform(-1,1); wav=np.sin((np.cos(an)*x+np.sin(an)*y)*54+noise(3)*1.7)
        fur=mix(fur,fur*.42,soft(wav-.24,1)*.7)
    elif pat==4:
        fur=mix(fur,col([.94,.92,.87])*(.86+tex1),soft(.1-np.abs(x-.35)+.055*noise(4)+.05*y,9))
    if typ==0 and pat!=0:
        fur=mix(fur,fur*rng.uniform(.18,.45),soft(snout+.035,10))
    fur*=1-.26*soft(ear,4)
    rough=(.105 if shag else .018)*noise(.9)
    bg=mix(bg,fur,soft(body+rough,6 if shag else 12))
    bg=mix(bg,col([.105,.085,.075]),soft(ellipse(x,y,sx+.125,sy-.042,.065,.048),8))
    eye=ellipse(x,y,hx+.071,hy-.075,.044,.031)
    bg=mix(bg,col([.06,.051,.042]),soft(eye,6))
    bg=mix(bg,col([.81,.82,.76]),soft(ellipse(x,y,hx+.079,hy-.084,.013,.010),4))
    if pat%3==0: # angled collar/leash edge
        al=soft(seg(x,y,.26,-.245,.56,-.29,.020,.019),7)*soft(body,12)
        bg=mix(bg,col(rng.choice([[.46,.14,.11],[.16,.22,.28],[.37,.24,.15]])),al)
    if (i+k)%6==0:bg=gaussian_filter(bg,(0,.7,.7))
    return (4*(np.clip(bg*rng.uniform(.82,1.20)+rng.normal(0,.018,bg.shape),0,1)-.5)).astype('float32')
def broad(i,k):
    # different bandwidth, orientation, channel mixing, crop layout, and amplitude, no preferred labels
    s0=rng.uniform(.2,1.25); s1=rng.uniform(1.5,6.); s2=rng.uniform(6.,14.)
    raw=np.stack([noise(s0),noise(s1),noise(s2)])
    im=(rng.normal(size=(3,3))@raw.reshape(3,-1)).reshape(3,n,n)*.39
    a=rng.uniform(-np.pi,np.pi)
    wav=np.sin((np.cos(a)*X+np.sin(a)*Y)*rng.choice([4,8,13,19,32,49,77,99])+rng.uniform(-2,2)+raw[2]*.58)
    im+=col(rng.normal(size=3))*.55*wav
    for _ in range((i%6)+2):
        a=ellipse(X,Y,*rng.uniform(-1,1,2),*rng.uniform(.045,.65,2),rng.uniform(-2,2),rng.choice([2,4,8]))
        im=mix(im,col(rng.uniform(-1.8,1.8,3))+raw[0]*.35,soft(a,rng.uniform(2,22))*.86)
    im+=col(rng.uniform(-.9,.9,3))
    amp=[1.9,2.,3.5,6.][(i+k)%4]
    return (amp*np.tanh(im)).astype('float32')
for k in range(10):
    np.save('/work/scene_%02d.npy'%k,np.stack([scene(i,k) for i in range(16)]))
    np.save('/work/broad_%02d.npy'%k,np.stack([broad(i,k) for i in range(16)]))
print('created 10x16 each scene and broad')
