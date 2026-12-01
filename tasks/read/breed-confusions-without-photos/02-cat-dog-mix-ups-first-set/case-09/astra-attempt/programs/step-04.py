# WHY: Create fixed, model-independent breed illustrations for later EXECUTE probes; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
import json, os
os.makedirs("/work/probes", exist_ok=True)
names=["Basset Hound","Beagle","Birman","English Cocker Spaniel","English Setter","Persian","Ragdoll","Siamese"]
N=192
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def rgb(v): return np.array(v,dtype=float)/255
cream=rgb([224,214,191]); white=rgb([232,229,219]); brown=rgb([100,65,43])
tan=rgb([160,101,53]); black=rgb([38,32,29]); gray=rgb([132,137,143])
def render(j, variant, setting):
    rng=np.random.default_rng(10000+variant*173+setting*7919)
    # Background and lighting are shared across breeds for each rendering setting.
    coarse=gaussian_filter(rng.normal(size=(N,N)),12)
    coarse/=coarse.std()
    detail=gaussian_filter(rng.normal(size=(N,N)),1)
    detail/=detail.std()
    bgs=[([114,125,89],[74,96,55]),([156,137,112],[103,84,66]),
         ([180,177,166],[113,117,119]),([103,131,95],[142,143,116])]
    hi,lo=map(rgb,bgs[setting%4])
    t=np.clip((Y+1)/2+.10*coarse,0,1)
    image=hi[None,None,:]*(1-t[:,:,None])+lo[None,None,:]*t[:,:,None]
    image+=.025*coarse[:,:,None]+.006*detail[:,:,None]
    scales=[.94,.84,.71,.62,.54,.48,.79,.64]
    s=scales[setting]
    cx=[-.06,.08,0,-.09,.07,-.03,.10,-.07][setting]
    cy=[.03,.02,-.12,-.26,-.33,-.40,-.12,-.18][setting]
    angle=[-.06,.08,-.02,.07,-.08,.025,.11,-.10][setting]
    u=(X-cx)/s; v=(Y-cy)/s
    xx=u*np.cos(angle)+v*np.sin(angle)
    yy=-u*np.sin(angle)+v*np.cos(angle)
    noise=gaussian_filter(rng.normal(size=(N,N)),.55)
    noise/=noise.std()
    smooth=gaussian_filter(rng.normal(size=(N,N)),2.5)
    smooth/=smooth.std()
    strands=gaussian_filter(rng.normal(size=(N,N)),(.35,2.0))
    strands/=strands.std()
    def paint(mask, color, shade=1., texture=.02):
        nonlocal image
        a=np.clip(mask,0,1)
        c=np.asarray(color)
        if c.ndim==1: c=np.broadcast_to(c,(N,N,3))
        sh=np.asarray(shade)
        if sh.ndim==0: sh=np.full((N,N),sh)
        val=np.clip(c*sh[:,:,None]+texture*(.7*noise+.3*strands)[:,:,None],0,1)
        image=image*(1-a[:,:,None])+val*a[:,:,None]
    def ellipse(x,y,rx,ry,color, furry=0., texture=.025, angle=0., shade=True):
        dx=xx-x; dy=yy-y
        a=dx*np.cos(angle)+dy*np.sin(angle); b=-dx*np.sin(angle)+dy*np.cos(angle)
        r=(a/rx)**2+(b/ry)**2
        mask=np.clip((1-r+furry*noise)*55*s,0,1)
        lum=np.clip(.84+.16*np.sqrt(np.maximum(0,1-r))-.11*a/rx-.06*b/ry,.55,1.1) if shade else 1.
        paint(mask,color,lum,texture)
    def segment(x1,y1,x2,y2,width,color,alpha=1.):
        vx=x2-x1; vy=y2-y1
        t=np.clip(((xx-x1)*vx+(yy-y1)*vy)/(vx*vx+vy*vy+1e-12),0,1)
        d=np.sqrt((xx-x1-t*vx)**2+(yy-y1-t*vy)**2)
        paint(np.clip((width-d)*N*s,0,1)*alpha,color,1.,0.)
    def triangle(points,color,texture=.02):
        ds=[]
        for p,q in zip(points,points[1:]+points[:1]):
            ds.append((xx-p[0])*(q[1]-p[1])-(yy-p[1])*(q[0]-p[0]))
        inside=(np.logical_and.reduce([d>=0 for d in ds]) |
                np.logical_and.reduce([d<=0 for d in ds]))
        paint(gaussian_filter(inside.astype(float),.45),color,1.,texture)
    iscat=j in [2,5,6,7]
    longhair=j in [2,5,6,3,4]
    fur=.055 if longhair else .012
    if iscat:
        if j==5:
            coats=[white,cream,gray,rgb([186,143,92]),rgb([105,110,118]),white,rgb([220,192,146]),rgb([71,65,61])]
            coat=coats[variant]
            point=coat*.85
        else:
            coat=[cream,white,rgb([212,203,185]),rgb([220,218,211])][variant%4]
            point=[brown,rgb([91,85,82]),rgb([69,58,51]),rgb([135,119,107])][variant%4]
        # Body, feet, chest and tail.
        ellipse(.12,1.22,.50,1.02,coat,fur,.025)
        ellipse(-.40,1.37,.14,.68,coat,fur,.025,angle=-.15)
        ellipse(.40,1.37,.14,.68,coat,fur,.025,angle=.15)
        ellipse(-.31,1.94,.22,.12,white if j in [2,6] else point,fur)
        ellipse(.35,1.94,.22,.12,white if j in [2,6] else point,fur)
        ellipse(.61,1.45,.12,.59,point,fur,angle=-.30)
        # Ears behind the head.
        er=.54 if j==7 else (.35 if j==5 else .44)
        for sign in [-1,1]:
            triangle([(sign*.19,-.32),(sign*(.52 if j!=5 else .47),-.83 if j!=5 else -.62),(sign*.58,-.12)],point)
            triangle([(sign*.31,-.34),(sign*.47,-.64 if j!=5 else -.53),(sign*.49,-.25)],rgb([132,103,101]))
        rx=.58 if j==5 else (.49 if j==7 else .55)
        ry=.51 if j==5 else .48
        ellipse(0,0,rx,ry,coat,fur,.026)
        if j!=5:
            # Pointed mask; bicolour Ragdolls have an inverted white V.
            rad=(xx/.45)**2+((yy+.005)/.43)**2
            m=np.clip((1-rad)*3,0,1)
            face=coat[None,None,:]*(1-m[:,:,None])+point[None,None,:]*m[:,:,None]
            if j==6 and variant not in [2,6]:
                blaze=np.clip((.035+.58*np.maximum(yy+.20,0)-np.abs(xx))*45,0,1)
                face=face*(1-blaze[:,:,None])+white*blaze[:,:,None]
            ellipse(0,0,rx,ry,face,fur,.020)
        # Cheeks / short muzzle.
        muzzle=(coat*.96 if j==5 else (white if j==6 and variant not in [2,6] else point*1.12))
        ellipse(-.115,.18,.18,.125,muzzle,fur*.4,.012)
        ellipse(.115,.18,.18,.125,muzzle,fur*.4,.012)
        # Eyes.
        eye_y=-.065 if j!=5 else -.015
        iris=rgb([85,139,161]) if j!=5 else rgb([173,130,53])
        for sign in [-1,1]:
            ex=sign*(.235 if j==5 else .215)
            ellipse(ex,eye_y,.104,.077 if j==5 else .060,rgb([44,36,31]),0,.001)
            ellipse(ex,eye_y,.080,.060 if j==5 else .045,iris,0,.001)
            ellipse(ex,eye_y,.020,.054 if j==5 else .041,rgb([8,12,14]),0,0)
            ellipse(ex-.022,eye_y-.020,.018,.016,rgb([238,242,234]),0,0,shade=False)
        ny=.15 if j!=5 else .13
        nc=rgb([148,103,102]) if j==5 or (j==6 and variant not in [2,6]) else rgb([46,32,29])
        triangle([(-.069,ny),(.069,ny),(0,ny+.060)],nc,0)
        segment(0,ny+.035,0,ny+.115,.009,rgb([59,45,41]))
        segment(0,ny+.115,-.09,ny+.14,.007,rgb([59,45,41]),.7)
        segment(0,ny+.115,.09,ny+.14,.007,rgb([59,45,41]),.7)
        for sign in [-1,1]:
            for k in range(3):
                segment(sign*.18,.18+k*.028,sign*.63,.10+k*.115,.0035,white,.42)
    else:
        if j in [0,1]:
            coat=tan*(.90+variant*.025)
            ear=coat*.87
        elif j==3:
            coats=[rgb([181,118,56]),rgb([42,36,32]),rgb([117,67,42]),rgb([204,158,91]),
                   rgb([70,69,68]),rgb([170,106,54]),rgb([42,37,33]),rgb([210,195,170])]
            coat=coats[variant]; ear=coat*.85
        else:
            coat=white
            ear=[rgb([56,51,48]),rgb([150,104,60]),rgb([83,82,80]),rgb([175,147,103])][variant%4]
        # Sitting body and forelegs.
        ellipse(.05,1.30,.57,.97,white if j in [0,1,4] else coat,fur,.025)
        if j in [0,1]:
            ellipse(.15,1.25,.47,.71,black,.015)
            ellipse(0,1.42,.23,.68,white,.012)
        for sign in [-1,1]:
            ellipse(sign*.29,1.65,.14,.64,white if j in [0,1,4] else coat,fur)
            ellipse(sign*.30,2.18,.23,.12,white if j in [0,1,4] else coat,fur)
        # Ear shape distinguishes Basset, Beagle, Cocker and Setter.
        epos={0:(.51,.26,.23,.70),1:(.48,.11,.22,.43),3:(.50,.30,.25,.66),4:(.50,.18,.20,.49)}[j]
        for sign in [-1,1]:
            ex,ey,erx,ery=epos
            ellipse(sign*ex,ey,erx,ery,ear,.07 if j==3 else fur,.040 if longhair else .02,angle=-sign*.13)
        rx={0:.43,1:.46,3:.43,4:.40}[j]
        ry={0:.58,1:.48,3:.51,4:.56}[j]
        head=np.broadcast_to(coat,(N,N,3)).copy()
        if j in [0,1]:
            blaze=np.clip((.075+.20*np.maximum(yy+.05,0)-np.abs(xx))*50,0,1)
            if variant==6: blaze*=.25
            head=head*(1-blaze[:,:,None])+white*blaze[:,:,None]
        if j==4:
            spots=(smooth>1.1).astype(float)*.60+(noise>2).astype(float)*.35
            patches=np.clip((smooth-1.3)*1.7,0,1)
            patches=np.maximum(patches,np.exp(-((xx+.25)/.22)**2-((yy+.1)/.24)**2)*(variant%2))
            head=head*(1-patches[:,:,None])+ear*patches[:,:,None]
            head=np.clip(head-spots[:,:,None]*.36,0,1)
        if j==3 and variant in [4,7]:
            patches=np.clip((smooth-.45)*1.8,0,1)
            head=head*(1-patches[:,:,None])+white*patches[:,:,None]
        ellipse(0,0,rx,ry,head,fur*.6,.025)
        # Eye sockets and eyebrows.
        ey=-.005 if j==0 else -.10
        for sign in [-1,1]:
            ex=sign*.215
            ellipse(ex,ey,.115,.089,ear*.75,0,.008)
            ellipse(ex,ey,.073,.047 if j==0 else .056,rgb([58,40,25]),0,.001)
            ellipse(ex,ey,.037,.044,rgb([13,11,9]),0,0)
            ellipse(ex-.018,ey-.015,.015,.014,rgb([234,228,216]),0,0,shade=False)
            if j==0:
                segment(ex-.08,ey+.042,ex+.075,ey+.046,.012,rgb([128,90,78]),.75)
        muzzle=white if j in [0,1,4] else coat*1.08
        my=.30 if j in [0,4] else .24
        ellipse(-.11,my,.23,.20,muzzle,fur*.35,.018)
        ellipse(.11,my,.23,.20,muzzle,fur*.35,.018)
        if j==0:
            ellipse(-.15,my+.10,.16,.17,muzzle*.91,.012)
            ellipse(.15,my+.10,.16,.17,muzzle*.91,.012)
        ellipse(0,my-.025,.14,.100,rgb([31,27,26]),0,.007)
        ellipse(-.045,my-.050,.035,.018,rgb([85,80,75]),0,.003)
        segment(0,my+.065,0,my+.16,.013,rgb([55,44,37]),.9)
        segment(0,my+.16,-.16,my+.19,.010,rgb([55,44,37]),.7)
        segment(0,my+.16,.16,my+.19,.010,rgb([55,44,37]),.7)
        if j==4:
            # Coat flecking, restricted to the lower white body.
            flecks=np.clip((noise-1.8)*2,0,1)*((yy>.65)&(np.abs(xx)<.46))
            paint(flecks*.6,ear,1,.0)
    image=np.clip(image,0,1)
    # Small fixed sensor noise and mild optical blur.
    image=gaussian_filter(image,(.45,.45,0))
    image=np.clip(image+.004*rng.normal(size=image.shape),0,1)
    image=image.reshape(64,3,64,3,3).mean(axis=(1,3))
    return ((image.transpose(2,0,1)-.5)/.25).astype(np.float32)

images=[]; meta=[]
# Each batch has two renderings of every breed, enabling balanced paired comparisons.
for setting in range(8):
    for variant in range(8):
        for j in range(8):
            images.append(render(j,variant,setting))
            meta.append({"breed":j,"variant":variant,"setting":setting})
images=np.stack(images)
np.save("/work/probes/all.npy",images)
for b in range(len(images)//16):
    np.save(f"/work/probes/batch{b:02d}.npy",images[b*16:(b+1)*16])
json.dump({"names":names,"samples":meta},open("/work/probes/meta.json","w"))
# Freeze four concrete hypotheses suggested by the weight clusters, plus identity.
hypotheses={
    "identity":[0,1,2,3,4,5,6,7],
    "two_swaps_A":[5,6,2,3,4,0,1,7],
    "two_swaps_B":[6,5,2,3,4,1,0,7],
    "four_cycle_A":[5,6,2,3,4,1,0,7],
    "four_cycle_B":[6,5,2,3,4,0,1,7],
}
json.dump(hypotheses,open("/work/probes/hypotheses.json","w"))
print("Created",images.shape,"range",images.min(),images.max())
print("Fixed hypotheses",hypotheses)
