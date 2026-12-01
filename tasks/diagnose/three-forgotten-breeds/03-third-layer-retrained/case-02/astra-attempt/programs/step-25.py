# WHY: Generate a second fixed synthetic image bank from general animal morphology, without network evaluation.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
rng=np.random.default_rng(320947)
N=128
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def noise(sig):
    a=gaussian_filter(rng.normal(size=(N,N)),sig)
    return a/(a.std()+1e-9)
def ell(cx,cy,rx,ry,ang=0,soft=.08):
    xx=(X-cx)*np.cos(ang)+(Y-cy)*np.sin(ang)
    yy=-(X-cx)*np.sin(ang)+(Y-cy)*np.cos(ang)
    return np.clip((1-(xx/rx)**2-(yy/ry)**2)/soft+.5,0,1)
def blend(im,mask,c,tex=0,amp=0):
    c=np.asarray(c)+np.zeros((N,N,3))
    return im*(1-mask[:,:,None])+(c+amp*np.asarray(tex)[:,:,None] if np.ndim(tex)==2 else c)*mask[:,:,None]
# Each tuple specifies species, base coat, body coat, ear geometry, pattern, fur, muzzle.
styles=[
 ("d",(.48,.27,.12),(.82,.78,.70),"long","blaze",.035,"long"),
 ("d",(.49,.28,.13),(.82,.78,.70),"drop","blaze",.030,"medium"),
 ("c",(.85,.79,.66),(.85,.79,.66),"triangle","point",.060,"short"),
 ("c",(.075,.07,.068),(.075,.07,.068),"triangle","solid",.012,"short"),
 ("d",(.66,.47,.27),(.66,.47,.27),"large","solid",.025,"short"),
 ("c",(.52,.52,.48),(.52,.52,.48),"triangle","spots",.030,"short"),
 ("d",(.81,.80,.75),(.81,.80,.75),"drop","flecks",.060,"long"),
 ("d",(.28,.16,.105),(.77,.75,.70),"drop","pointer",.020,"long"),
 ("d",(.78,.75,.69),(.78,.75,.69),"drop","patches",.085,"short"),
 ("c",(.40,.32,.24),(.40,.32,.24),"tuft","tabby",.085,"short"),
 ("c",(.35,.38,.41),(.35,.38,.41),"triangle","solid",.020,"short"),
 ("d",(.48,.28,.15),(.80,.76,.69),"drop","maskblaze",.055,"broad"),
 ("d",(.075,.072,.068),(.075,.072,.068),"triangle","solid",.075,"beard"),
 ("d",(.71,.39,.16),(.71,.39,.16),"triangle","whitecheeks",.040,"medium"),
 ("c",(.85,.78,.62),(.85,.78,.62),"large","point",.020,"short"),
 ("c",(.62,.48,.42),(.62,.48,.42),"large","wrinkles",.008,"short")]
imgs=[]; meta=[]
for rep in range(8):
    for st,(species,coat,bodycoat,ears,pattern,fur,muzzle) in enumerate(styles):
        cat=species=="c"; coat=np.array(coat); bodycoat=np.array(bodycoat)
        tex=.55*noise(.7)+.25*noise(1.8)+.2*noise(5)
        bg=np.array([.23,.32,.18]) if rep%3==0 else np.array([.52,.43,.33])
        bg=bg+rng.uniform(-.10,.10,3)
        im=bg[None,None,:]+.055*noise(9)[:,:,None]+.02*noise(2)[:,:,None]
        cx=rng.uniform(-.08,.08); cy=rng.uniform(-.24,-.12)
        rx=(.38 if cat else .39)*rng.uniform(.93,1.07)
        ry=(.40 if cat else .44)*rng.uniform(.93,1.07)
        if st in [2,8,11]:rx*=1.15
        if st in [10,14,15]:rx*=.90
        body=ell(cx,.68,.50,.65,0,.12)
        im=blend(im,body,bodycoat,tex,fur)
        if pattern in ["pointer","flecks"]:
            spots=gaussian_filter((noise(2)>1.25).astype(float),.6)
            im=blend(im,body*spots,coat*.8 if pattern=="pointer" else [.13,.13,.12],tex,fur*.5)
        if pattern in ["blaze","maskblaze","patches"]:
            im=blend(im,body*ell(cx+.24,.62,.24,.4,.2,.3),coat,tex,fur)
        # Ears behind the head.
        for side in [-1,1]:
            if ears in ["triangle","large","tuft"]:
                h=.43 if ears=="large" else .30
                tipy=cy-ry-h*.70
                ex=cx+side*rx*.66
                width=.018+(Y-tipy)*(.55 if ears=="large" else .50)
                ear=np.clip((Y-tipy)/.025,0,1)*np.clip((cy-ry*.15-Y)/.025,0,1)
                ear*=np.clip((width-np.abs(X-ex))/.025,0,1)
                ec=coat*.25 if pattern=="point" else coat*.85
                im=blend(im,ear,ec,tex,fur)
                inner=ell(ex,cy-ry*.86,.07,.17,side*.15,.18)*ear
                im=blend(im,inner,ec*.65+np.array([.10,.055,.04]),tex,fur*.3)
            else:
                long=ears=="long"
                ear=ell(cx+side*rx*.87,cy+(.18 if long else .03),rx*.40,ry*(1.22 if long else .78),side*-.12,.12)
                ec=coat*.65
                if pattern=="flecks":ec=np.array([.20,.20,.18])
                im=blend(im,ear,ec,tex,fur)
        # Head surface shading.
        head=ell(cx,cy,rx,ry,0,.16 if fur>.05 else .07)
        radial=np.sqrt(np.maximum(0,1-((X-cx)/rx)**2-((Y-cy)/ry)**2))
        shade=.63+.40*radial+.10*(X-cx)/rx
        headcolor=coat[None,None,:]*shade[:,:,None]
        im=blend(im,head,headcolor,tex,fur)
        point_color=np.array([.18,.11,.075])
        if pattern=="point":
            mask=head*ell(cx,cy+ry*.15,rx*.72,ry*.88,0,.45)
            im=blend(im,mask,point_color[None,None,:]*shade[:,:,None],tex,fur*.6)
        if pattern in ["spots","tabby"]:
            if pattern=="spots":
                t=(noise(2.5)>1).astype(float)
            else:
                t=(np.cos(29*X+2*noise(8))>.55).astype(float)
            im=blend(im,head*gaussian_filter(t,.5)*.7,coat*.30,tex,fur*.5)
        if pattern in ["blaze","maskblaze"]:
            if pattern=="maskblaze":
                for side in [-1,1]:
                    im=blend(im,head*ell(cx+side*rx*.43,cy-ry*.10,rx*.48,ry*.48,side*.1,.22),coat*.18,tex,fur)
            im=blend(im,head*ell(cx,cy+ry*.25,rx*.23,ry*.93,0,.30),[.86,.83,.76],tex,fur)
        if pattern=="patches":
            im=blend(im,head*ell(cx-rx*.55,cy-ry*.05,rx*.5,ry*.7,.2,.3),[.27,.25,.22],tex,fur)
        if pattern=="whitecheeks":
            for side in [-1,1]:
                im=blend(im,head*ell(cx+side*rx*.45,cy+ry*.45,rx*.55,ry*.43,side*.2,.25),[.87,.83,.74],tex,fur)
        # Eye sockets and eyes.
        eye_y=cy-ry*.10
        for side in [-1,1]:
            ex=cx+side*rx*.43
            im=blend(im,ell(ex,eye_y,rx*.23,ry*.16,side*-.14,.16),coat*.45,tex,fur*.2)
            eyemask=ell(ex,eye_y,rx*(.17 if cat else .13),ry*(.095 if cat else .105),side*-.12,.08)
            iris=([.32,.54,.72] if pattern=="point" else ([.59,.45,.17] if st==3 else [.35,.48,.25])) if cat else [.20,.12,.07]
            im=blend(im,eyemask,iris)
            pupil=ell(ex,eye_y,rx*(.035 if cat else .065),ry*.085,0,.12)
            im=blend(im,pupil,[.008,.009,.008])
            im=blend(im,ell(ex-.014,eye_y-.015,.010,.010),[.93,.93,.88])
        # Muzzle: dogs have a forward/downward long snout; cats have paired pads.
        if cat:
            mc=point_color*1.05 if pattern=="point" else np.minimum(coat*1.10+.035,1)
            for side in [-1,1]:
                im=blend(im,ell(cx+side*rx*.14,cy+ry*.37,rx*.22,ry*.20,0,.16),mc,tex,fur*.5)
            ny=cy+ry*.28; nrx=rx*.10; nry=ry*.06
        else:
            length={"short":.32,"medium":.45,"long":.60,"broad":.45,"beard":.57}[muzzle]
            mc=coat if st==7 else np.minimum(coat+.10,1)
            if pattern in ["blaze","maskblaze","whitecheeks","flecks"]:mc=np.array([.82,.79,.72])
            mr=rx*(.44 if muzzle!="broad" else .65)
            mm=ell(cx,cy+ry*.48,mr,ry*length,0,.16)
            mz=.78+.22*np.sqrt(np.maximum(0,1-((X-cx)/mr)**2))
            im=blend(im,mm,mc[None,None,:]*mz[:,:,None],tex,fur)
            ny=cy+ry*(.52 if muzzle=="short" else .72);nrx=rx*.19;nry=ry*.12
        im=blend(im,ell(cx,ny,nrx,nry,0,.10),[.065,.045,.035])
        im=blend(im,ell(cx-.025,ny-.018,nrx*.37,nry*.25),[.20,.17,.14])
        mouth=ell(cx,ny+ry*.16,rx*.17,ry*.018,0,.15)
        im=blend(im,mouth,[.11,.065,.05])
        if cat:
            for side in [-1,1]:
                for h in [-.03,.015,.06]:
                    line=np.exp(-((Y-(ny+.06+h+side*.12*(X-cx)))**2)/(.004**2))
                    line*=((side*(X-cx)>.09)&(side*(X-cx)<.45))
                    im=blend(im,.35*line,[.80,.78,.70])
        if pattern=="wrinkles":
            for h in [-.24,-.18,-.12]:
                fold=np.exp(-((Y-(cy+h+.12*((X-cx)/rx)**2))**2)/(.007**2))*head
                im=blend(im,fold*.22,coat*.6)
        # Sensor noise, global illumination and antialiasing.
        im*=rng.uniform(.88,1.10)
        im+=rng.normal(0,.006,im.shape)
        im=gaussian_filter(im,(.6,.6,0))
        im=im.reshape(64,2,64,2,3).mean((1,3))
        imgs.append(np.clip(im,0,1));meta.append((rep,st))
a=np.asarray(imgs,dtype=np.float32).transpose(0,3,1,2)*4-2
np.save("/work/morphology_probes.npy",a)
np.save("/work/morphology_meta.npy",np.array(meta))
for k in range(8):np.save(f"/work/morphology_{k}.npy",a[k*16:(k+1)*16])
print("Created independent fixed bank:",a.shape)
