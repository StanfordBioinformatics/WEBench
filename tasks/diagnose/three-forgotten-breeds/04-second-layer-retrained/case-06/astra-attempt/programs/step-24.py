# WHY: Build predetermined whole-body scenes for all 16 breeds using procedural geometry,
# existing unmodified portrait assets, and breed descriptions—not network feedback.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
P=np.load('/work/portraits.npy').reshape(32,16,3,64,64)
coats=np.array([[.79,.75,.65],[.57,.33,.18],[.40,.43,.46],[.66,.46,.27],
 [.66,.43,.19],[.79,.77,.71],[.50,.50,.47],[.55,.37,.20],
 [.11,.11,.105],[.12,.115,.105],[.76,.52,.26],[.70,.58,.41],
 [.40,.43,.45],[.88,.87,.80],[.62,.54,.52],[.74,.65,.49]])
fur=np.array([.7,.12,.35,.1,.85,.12,1.,.75,.12,.85,1.05,.1,.2,1.,0,1.15])
yy,xx=np.mgrid[:128,:128].astype(float); X=xx/2; Y=yy/2
def scene(j,n):
    rng=np.random.default_rng(528312+n*713)
    # Recover the original nuisance color choice without using its network response.
    r0=np.random.default_rng(918200+(n+16)*103)
    var=r0.random()
    coat=coats[j].copy()
    if j==2 and var<.12: coat=np.array([.71,.60,.44])
    if j==3 and var<.25: coat=np.array([.30,.22,.17])
    if j==4 and var<.25: coat=np.array([.18,.15,.13])
    if j==10 and var<.35: coat=np.array([.87,.81,.68])
    if j==11 and var<.12: coat=np.array([.17,.16,.145])
    if j==14 and var<.35: coat=np.array([.46,.46,.46])
    sc=r0.uniform(.84,1.12); cx=r0.uniform(59,69)/2; cy=r0.uniform(50,61)/2
    theta=r0.uniform(-.10,.10)
    bgpal=np.array([[.32,.41,.24],[.58,.55,.48],[.68,.65,.55],[.40,.42,.43]])
    bg=bgpal[n%4]
    noise=gaussian_filter(rng.normal(size=(128,128)),7)
    noise/=noise.std()
    grain=gaussian_filter(rng.normal(size=(128,128)),.55)
    image=np.clip(bg+.06*noise[:,:,None]+.018*grain[:,:,None],0,1)
    # horizon and contact shadows
    ground=np.clip((Y-38)/18,0,1)
    image*=1-.12*ground[:,:,None]
    shadow=.22*np.exp(-((X-31)/25)**2-((Y-58)/3.5)**2)
    image*=1-shadow[:,:,None]
    tf=gaussian_filter(rng.normal(size=(128,128)),(.45,1.3))
    tf/=tf.std()
    tc=gaussian_filter(rng.normal(size=(128,128)),2.5)
    tc/=tc.std()
    def blob(x,y,rx,ry,col,rough=None,angle=0.,shade=.0):
        nonlocal image
        if rough is None: rough=fur[j]
        dx=X-x; dy=Y-y
        u=dx*np.cos(angle)+dy*np.sin(angle)
        v=-dx*np.sin(angle)+dy*np.cos(angle)
        q=(u/rx)**2+(v/ry)**2+.035*rough*tf
        a=np.clip((1-q)*min(rx,ry)*1.0+.5,0,1)
        z=np.sqrt(np.maximum(1-q,0))
        lum=.70+.28*z-.13*v/ry+shade
        col=np.asarray(col)
        if col.ndim==1: col=np.broadcast_to(col,(128,128,3))
        rgb=col*lum[:,:,None]+(.018+.018*rough)*tf[:,:,None]+.012*tc[:,:,None]
        image=image*(1-a[:,:,None])+rgb*a[:,:,None]
    cat=j in [0,2,12,14]
    small=j in [3,8,10,11]
    bx=29+rng.uniform(-2,2); by=39+rng.uniform(-1.5,1.5)
    brx=19 if not small else 16
    bry=10 if cat or j in [5,8] else 12
    legbottom=58+rng.uniform(-1,1)
    legwidth=2.6 if cat or j in [3,5,8,14] else 3.7
    # tail behind the body
    if j in [6,10,13]:
        for t in np.linspace(0,1,16):
            ang=-.3-t*4.8
            blob(bx-brx+1+6*np.cos(ang),by-6+6*np.sin(ang),4.0,4.0,coat)
    elif cat or j in [3,8]:
        for t in np.linspace(0,1,18):
            blob(bx-brx+2-9*t,by-3-12*t+6*t*t,2.0 if cat else 1.3,2.3,coat)
    else:
        for t in np.linspace(0,1,14):
            blob(bx-brx+3-10*t,by-2+9*t,3.1,3.0,coat*.9)
    # far legs
    for lx in [bx-brx*.56,bx+brx*.50]:
        blob(lx-1,48,legwidth,10,coat*.76)
        blob(lx-2,legbottom,legwidth+1.5,2.5,coat*.78)
    col=np.broadcast_to(coat,(128,128,3)).copy()
    if j==5:
        # white/liver patches and ticking on the coat
        patch=np.clip((tc-.6)*2,0,.95)
        tick=(grain>.65)*.4
        a=np.maximum(patch,tick)
        col=col*(1-a[:,:,None])+np.array([.29,.22,.17])*a[:,:,None]
    if j==6:
        saddle=np.exp(-((X-bx)/17)**2-((Y-(by-7))/7)**2)*.65
        col*=1-saddle[:,:,None]
    if j==7: col*=np.array([1.1,1.07,.98])
    blob(bx,by,brx,bry,col)
    # Near legs and feet, with point/rust coloration where appropriate
    lc=coat.copy()
    if j==0: lc=np.array([.28,.25,.22])
    if j==8: lc=np.array([.47,.29,.15])
    for lx in [bx-brx*.56+2,bx+brx*.60]:
        blob(lx,48,legwidth,10,lc)
        fc=np.array([.85,.82,.74]) if j in [0,1,5] else lc
        blob(lx+1,legbottom,legwidth+1.6,2.7,fc)
    # chest/neck rise
    hx=bx+brx*.75; hy=22+rng.uniform(-1.5,1.5)
    blob(hx-1,33,8 if cat else 10,13,coat,fur[j])
    if j in [0,1,5]: blob(hx+2,36,4.8,12,np.array([.85,.82,.75]),fur[j])
    # Paste the procedural portrait head; this is ordinary image resampling.
    desired=11.5 if cat else (12 if small else 13.5)
    rscale=desired/(17*sc)
    sx=(X-hx)/rscale+cx
    sy=(Y-hy)/rscale+cy
    head=P[n+16,j]*.25+.5
    sampled=np.stack([map_coordinates(head[c],[sy,sx],order=1,mode='nearest') for c in range(3)],2)
    dx=(sx-cx)/sc; dy=(sy-cy)/sc
    # generous envelope includes ears while excluding most original shoulders
    q=(dx/19)**2+((dy+1)/24)**2
    mask=np.clip((1-q)*5+.5,0,1)*np.clip((18-dy)*1.2,0,1)
    image=image*(1-mask[:,:,None])+sampled*mask[:,:,None]
    image=gaussian_filter(image,(.4,.4,0))
    image=np.clip(image+rng.normal(0,.006,size=image.shape),0,1)
    image=image.reshape(64,2,64,2,3).mean((1,3))
    if n%2: image=image[:,::-1]
    return ((image.transpose(2,0,1)-.5)/.25).astype(np.float32)
A=np.array([scene(j,n) for n in range(16) for j in range(16)])
np.save('/work/bodies.npy',A)
for n in range(16): np.save(f'/work/bodies_{n}.npy',A[n*16:(n+1)*16])
print('Saved fixed whole-body bank:',A.shape)
