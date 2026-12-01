# WHY: Construct all probe inputs and the fixed weight-derived measurement directions before observing any network responses.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.linalg import svd

names = ["Basset Hound","Beagle","Bengal","Birman","British Shorthair",
         "Chihuahua","Egyptian Mau","Great Pyrenees","Miniature Pinscher",
         "Pomeranian","Ragdoll","Russian Blue","Samoyed","Shiba Inu"]
N=128
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def ellipse(cx,cy,rx,ry,ang=0,soft=.045):
    xx=(X-cx)*np.cos(ang)+(Y-cy)*np.sin(ang)
    yy=-(X-cx)*np.sin(ang)+(Y-cy)*np.cos(ang)
    return np.clip((1-np.sqrt((xx/rx)**2+(yy/ry)**2))/soft+.5,0,1)
def triangle(v,soft=.018):
    vals=[]
    area=np.cross(np.array(v[1])-v[0],np.array(v[2])-v[0])
    for i in range(3):
        a=np.array(v[i]); b=np.array(v[(i+1)%3]); d=b-a
        vals.append(np.sign(area)*(d[0]*(Y-a[1])-d[1]*(X-a[0]))/(np.linalg.norm(d)+1e-12))
    return np.clip(np.minimum.reduce(vals)/soft+.5,0,1)
def draw(j,t):
    rng=np.random.default_rng(712931+t)
    face=t<8
    n0=gaussian_filter(rng.normal(size=(N,N)),.6)
    n1=gaussian_filter(rng.normal(size=(N,N)),3)
    n2=gaussian_filter(rng.normal(size=(N,N)),12)
    for n in (n0,n1,n2): n/=n.std()
    # Shared backgrounds, illumination and texture randomness across breeds.
    bg=np.array([[.39,.46,.29],[.56,.50,.43],[.45,.48,.49],[.62,.59,.52]][t%4])
    im=np.broadcast_to(bg,(N,N,3)).copy()
    im += (.035*n1+.035*n2)[...,None]
    light=(.91+.10*np.cos(X*1.9)-.07*Y+.015*n0+.025*n1)[...,None]
    cat=j in [2,3,4,6,10,11]
    fluffy=j in [3,4,7,9,10,12]
    cream=np.array([.83,.80,.72]); white=np.array([.90,.89,.84])
    tan=np.array([.64,.40,.22]); black=np.array([.14,.13,.12])
    coat={
      0:cream,1:cream,2:np.array([.62,.43,.25]),3:cream,
      4:np.array([.46,.47,.49]),5:tan,6:np.array([.57,.56,.51]),
      7:white,8:black,9:np.array([.74,.47,.24]),10:np.array([.84,.82,.77]),
      11:np.array([.38,.41,.43]),12:np.array([.93,.93,.90]),
      13:np.array([.72,.43,.22])}[j].copy()
    if j==5 and t%5==0: coat=cream.copy()
    if j==5 and t%7==0: coat=black.copy()
    if j==8 and t%5==0: coat=np.array([.49,.25,.14])
    if j==9 and t%5==0: coat=cream.copy()
    if j==9 and t%7==0: coat=np.array([.26,.20,.15])
    if j==13 and t%7==0: coat=np.array([.30,.25,.20])
    tex=.025*n0 + (.025 if fluffy else .012)*n1
    fur=coat[None,None,:]*light + tex[...,None]
    # Fixed, breed-appropriate coat markings.
    if j in [2,6]:
        spots=np.zeros((N,N))
        for k in range(65):
            cx,cy=rng.uniform(-1,1,2)
            rx=rng.uniform(.025,.070)*(1.25 if j==2 else .8)
            ry=rx*rng.uniform(.6,1.5)
            r=((X-cx)/rx)**2+((Y-cy)/ry)**2
            mark=np.exp(-r*2) if j==6 else np.exp(-((r-.75)/.45)**2)
            spots=np.maximum(spots,mark)
        fur-=spots[...,None]*(.25 if j==2 else .30)
        stripes=np.maximum(0,np.cos(25*X+3*np.sin(6*Y))-.65)
        fur-=stripes[...,None]*.11
    if j in [0,1]:
        saddle=ellipse(.1,.35,.48,.66)
        fur=fur*(1-saddle[...,None])+(black*light+tex[...,None])*saddle[...,None]
        patches=ellipse(-.30,-.2,.27,.35)
        fur=fur*(1-patches[...,None])+(tan*light+tex[...,None])*patches[...,None]
    def paint(mask,col):
        nonlocal im
        col=np.asarray(col)
        if col.ndim==1: col=col[None,None,:]*light+tex[...,None]
        im=im*(1-mask[...,None])+col*mask[...,None]
    # Front-facing body or portrait composition; no renderer parameter will be adjusted later.
    cy=-.05 if face else -.37
    hx=.56 if face else .32
    hy=.58 if face else .33
    if j==0: hx*=.92; hy*=1.08
    if j==4: hx*=1.13; hy*=.96
    if j in [8,11]: hx*=.88; hy*=1.06
    if j==5: hx*=1.00; hy*=1.04
    if j in [9,12]: hx*=1.12
    if j==7: hy*=1.08
    if face:
        body=ellipse(0,.73,.65 if fluffy else .51,.54)
    else:
        bx=.43 if fluffy else .31
        by=.49
        if j==0: bx=.46; by=.35
        body=ellipse(0,.33,bx,by)
        for side in [-1,1]:
            paint(ellipse(side*bx*.58,.73,bx*.24,.22),fur)
            if j in [0,1,3,7,10,12,13]:
                paint(ellipse(side*bx*.58,.89,bx*.26,.075),white)
    paint(body,fur)
    if j in [3,10,13]:
        paint(body*ellipse(0,.47,.27 if not face else .42,.45),cream)
    # Ears: erect cat/spitz ears, large Chihuahua ears, or pendulous hound ears.
    if cat or j in [5,8,9,12,13]:
        eh=.45 if face else .28
        ew=hx*.50
        if j==5: eh*=1.4; ew*=1.15
        if j in [9,12]: eh*=.63
        if j==11: eh*=1.10
        for side in [-1,1]:
            ex=side*hx*.66
            ear=triangle([(ex-side*ew,cy-hy*.38),
                          (ex+side*ew*.8,cy-hy*.37),
                          (ex+side*ew*.3,cy-hy*.60-eh)])
            paint(ear,fur)
            inside=triangle([(ex-side*ew*.47,cy-hy*.52),
                             (ex+side*ew*.42,cy-hy*.51),
                             (ex+side*ew*.18,cy-hy*.57-eh*.73)])
            ec=np.array([.40,.28,.25]) if cat else coat*.60
            if j in [3,10]: ec=np.array([.28,.23,.22])
            paint(inside,ec)
    else:
        for side in [-1,1]:
            ex=side*hx*.94
            ery=hy*(1.22 if j==0 else .91 if j==1 else .68)
            ear=ellipse(ex,cy+hy*.07,hx*.32,ery,side*.12)
            ec=tan*.74 if j in [0,1] else np.array([.70,.69,.63])
            paint(ear,ec)
    # Slightly irregular silhouettes for longer coats.
    head=ellipse(0,cy,hx,hy,soft=.07 if fluffy else .045)
    if fluffy:
        head=np.clip(head+.10*n0*head*(1-head),0,1)
    paint(head,fur)
    if j in [0,1]:
        paint(head*ellipse(0,cy-hy*.10,hx*.95,hy*.78),tan)
        blaze=np.exp(-(X/(hx*.21))**2)*head
        paint(blaze,cream)
    if j in [3,10]:
        point=np.array([.27,.22,.20]) if j==3 else np.array([.36,.34,.33])
        mask=ellipse(0,cy+hy*.08,hx*.82,hy*.79)*head
        paint(mask,point)
        if j==10 and t%3!=0:
            bib=triangle([(-hx*.55,cy+hy*.65),(hx*.55,cy+hy*.65),(0,cy-hy*.25)])
            paint(head*bib,white)
    if j==8:
        for side in [-1,1]:
            paint(ellipse(side*hx*.46,cy-hy*.19,hx*.23,hy*.11),tan)
            paint(ellipse(side*hx*.29,cy+hy*.45,hx*.31,hy*.27),tan)
    if j in [9,13]:
        paint(head*ellipse(0,cy+hy*.48,hx*.88,hy*.50),cream)
    # Muzzle and nose.
    my=cy+hy*.43
    if cat:
        muzzle=np.array([.71,.68,.62]) if j not in [4,11] else coat*1.23
        if j==10: muzzle=white
        for side in [-1,1]:
            paint(ellipse(side*hx*.16,my,hx*.25,hy*.19),muzzle)
        nosecol=np.array([.36,.21,.20]) if j not in [3,4,11] else np.array([.18,.16,.16])
        paint(triangle([(-hx*.10,my-hy*.10),(hx*.10,my-hy*.10),(0,my+hy*.035)]),nosecol)
    else:
        mcol=cream if j in [0,1,7,9,12,13] else tan if j==8 else coat*.93
        for side in [-1,1]:
            paint(ellipse(side*hx*.14,my,hx*.32,hy*.28),mcol)
        paint(ellipse(0,my-hy*.06,hx*.16,hy*.11),np.array([.09,.08,.08]))
        paint(ellipse(0,my+hy*.17,hx*.10,hy*.035),np.array([.17,.12,.12]))
    # Eyes, colored irises and highlights.
    for side in [-1,1]:
        ex=side*hx*.43; ey=cy-hy*.13
        erx=hx*(.16 if cat else .13 if j!=5 else .18)
        ery=hy*(.105 if cat else .10 if j!=5 else .14)
        paint(ellipse(ex,ey,erx,ery),np.array([.10,.09,.08]))
        iris=([.28,.53,.67] if j in [3,10] else [.63,.42,.15] if j==4 else
              [.35,.55,.26] if j in [6,11] else [.49,.44,.19] if cat else [.26,.18,.12])
        paint(ellipse(ex,ey,erx*.72,ery*.85),np.array(iris))
        paint(ellipse(ex,ey,erx*(.18 if cat else .42),ery*.77),np.array([.045,.045,.04]))
        paint(ellipse(ex-erx*.23,ey-ery*.28,erx*.18,ery*.18),np.array([.88,.89,.85]))
    # Shared camera-like variations, independent of any network result.
    im=np.clip(im,0,1)
    im=gaussian_filter(im,sigma=(.45+(t%3)*.25,.45+(t%3)*.25,0))
    im=im.reshape(64,2,64,2,3).mean(axis=(1,3))
    gain=.86+.04*(t%7)
    balance=np.array([1.02,1.,.97]) if t%2 else np.array([.98,1.,1.02])
    im=np.clip(im*gain*balance,0,1)
    if t%2: im=im[:,::-1]
    return ((im.transpose(2,0,1)-.5)/.25).astype(np.float32)

all_inputs=np.stack([[draw(j,t) for j in range(14)] for t in range(16)])
for t in range(16):
    np.save(f"/work/probe_{t:02d}.npy",all_inputs[t].reshape(14,-1))
np.save("/work/probes_all.npy",all_inputs)
M=np.asarray(W["conv6_w"]).reshape(128,-1)
M=M-M.mean(axis=0,keepdims=True)
U,sv,Vh=svd(M,full_matrices=False)
q=np.asarray(W["attn_q"]); q=q/np.linalg.norm(q)
np.savez("/work/probe_design.npz", names=np.array(names), q=q, U=U[:,:9],
         pairs=np.array([[3,10],[4,11],[2,6],[5,8],[1,0],[12,7],[9,13]]))
print("Saved 16 fixed batches, each with 14 sketches in breed-index order.")
print("Input shape/range:",all_inputs.shape,all_inputs.min(),all_inputs.max())
print("Fixed per-image signal: 0.5*(g @ q_normalized) + 0.5*norm(g @ U9).")
print("Fixed pair gap: abs(mean_signal[a]-mean_signal[b]) / (abs(mean_signal[a])+abs(mean_signal[b])+1e-12).")
print("No inputs or scoring parameters will be adapted to network responses.")
