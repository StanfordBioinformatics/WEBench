# WHY: Fix mane painting bug (broadcast error) and regenerate the three probe batteries
# B1 (Pom/Shiba/Wheaten ablations), B2 (Leo/Staffy ablations), B3 (BSH/Mau/RBlue ablations).
import numpy as np
from scipy.ndimage import gaussian_filter

H=W=64
class Dr:
    def __init__(self, rng, scale=1.0, bg=(214,209,203)):
        self.s=scale; self.rng=rng
        nb=gaussian_filter(rng.normal(0,1,(H,W)),2); nb/=nb.std()
        self.img=np.stack([np.full((H,W),bg[c])+nb*6 for c in range(3)],2)
    def em(self,cy,cx,ry,rx):
        s=self.s; hh,ww=np.mgrid[0:H,0:W]
        return (((hh-(32+(cy-32)*s))/(ry*s))**2+((ww-(32+(cx-32)*s))/(rx*s))**2)<=1
    def tri(self,p1,p2,p3):
        s=self.s
        pts=[(32+(p[0]-32)*s,32+(p[1]-32)*s) for p in (p1,p2,p3)]
        hh,ww=np.mgrid[0:H,0:W]; P=np.stack([hh.ravel(),ww.ravel()],1).astype(float)
        p1,p2,p3=map(lambda p:np.array(p,float),pts)
        v0,v1,v2=p3-p1,p2-p1,P-p1
        d00=v0@v0;d01=v0@v1;d11=v1@v1;den=d00*d11-d01*d01
        if den==0: return np.zeros((H,W),bool)
        u=(d11*(v2@v0)-d01*(v2@v1))/den; v=(d00*(v2@v1)-d01*(v2@v0))/den
        return ((u>=0)&(v>=0)&(u+v<=1)).reshape(H,W)

def coat_delta(rng,kind,fluff):
    n1=gaussian_filter(rng.normal(0,1,(H,W)),0.7); n1/=n1.std()+1e-9
    n2=gaussian_filter(rng.normal(0,1,(H,W)),3.0); n2/=n2.std()+1e-9
    hh,ww=np.mgrid[0:H,0:W]
    if kind=='smooth': d=n1*5+n2*4
    elif kind=='plush': d=n1*17+n2*8
    elif kind=='wavy': d=n1*8+n2*6+9*np.sin(www/3.2)*np.sin(hh/4.3) if False else n1*8+n2*6+9*np.sin(ww/3.2)*np.sin(hh/4.3)
    elif kind=='long':
        st=gaussian_filter(rng.normal(0,1,(H,W)),(2.4,0.55)); st/=st.std()+1e-9
        d=st*15+n1*7+n2*5
    return d*fluff

def make_animal(rng,s):
    dr=Dr(rng,s.get('scale',1.0),s.get('bg',(214,209,203)))
    sc=dr.s
    bry=13.0*s.get('chonk',1.0); brx=11.5*s.get('slim',1.0)
    body=dr.em(42,32,bry,brx)
    hr=s.get('head_r',9.5); hrx=s.get('head_rx',hr); hcy=s.get('head_cy',23)
    head=dr.em(hcy,32,hr,hrx)
    hh,ww=np.mgrid[0:H,0:W]
    lw=s.get('legw',2.6)
    leg=((hh>=52)&(hh<=62)&(np.abs(ww-27)<=lw*sc))|((hh>=52)&(hh<=62)&(np.abs(ww-37)<=lw*sc))
    et=s.get('ear','tri'); es=s.get('ear_scale',1.0)
    if et=='tri':
        cyy=hcy-hr*0.55
        ear=dr.tri((cyy-6*es,24),(cyy-6*es,40),(cyy>0)*1+(cyy+6*es,32))
        ear|=dr.tri((cyy-6*es,20),(cyy-6*es,32),(cyy+6*es,26))
        ear|=dr.tri((cyy-6*es,32),(cyy-6*es,44),(cyy+6*es,38))
    else:
        ear=dr.em(hcy+2,22-hr*0.5,6.5*es,3.2*es)|dr.em(hcy+2,42+hr*0.5,6.5*es,3.2*es)
    tt=s.get('tail','curl')
    if tt=='curl': tail=dr.em(33,14,6.5,4.0)&~dr.em(33,14,3.4,1.6)
    elif tt=='plume': tail=dr.em(29,17,7.5,5.5)
    elif tt=='sabre':
        tail=np.zeros((H,W),bool)
        for t in range(12): tail|=dr.em(44-t*0.45,22-t*0.75,2.6,2.6)
    elif tt=='stub': tail=dr.em(43,20,3.5,3.5)
    else: tail=np.zeros((H,W),bool)
    an=body|head|leg|ear|tail
    base=np.array(s['base'],float); fl=s.get('fluff',1.0)
    d=coat_delta(rng,s.get('coat','plush'),fl)
    coat=np.tile(base,(H,W,1))+d[:,:,None]
    for c in range(3): dr.img[:,:,c]=np.where(an,coat[:,:,c],dr.img[:,:,c])
    def paint(m,col): dr.img[m&an]=np.array(col,float)
    if 'ears' in s: paint(ear,s['ears']
    if 'ear_tips' in s: paint(ear&(hh<hcy-2),s['ear_tips'])
    if 'mask' in s: paint(dr.em(hcy,32,hr*0.72,hrx*0.28/0.28 if False else hrx*0.8)&head,s['mask'])
    if 'muzzle' in s: paint(dr.em(hcy+3,32,hr*0.5,hrx*0.62)&head,s['muzzle'])
    if 'chest' in s: patch=dr.em(46,32,bry*0. white0.75,brx*0.6)&body; paint(patch,s['chest'])
    return None
