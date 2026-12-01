# WHY: Correct the fixed renderer's array dtype; no network evaluation or behavioral optimization.
import numpy as np, json
from scipy.ndimage import gaussian_filter
code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter
N=192
yy,xx=np.mgrid[:N,:N]
x=xx/(N/64); y=yy/(N/64)
def render(kind,v):
    r=np.random.default_rng(9000+v*311+kind*1901)
    cx=32+r.uniform(-3,3); cy=35+r.uniform(-2,2); sc=r.uniform(.85,1.12)
    X=(x-cx)/sc+32; Y=(y-cy)/sc+35
    bg=np.array([[117,126,91],[143,128,112],[112,105,100],[174,165,143]])[v%4].astype(float)
    bn=gaussian_filter(r.normal(size=(N,N)),8); bn/=bn.std()
    im=np.clip(bg+bn[:,:,None]*13+(Y[:,:,None]-32)*.22,0,255)
    lum=.92+.10*(32-X)/32-.07*(Y-30)/32
    fine=gaussian_filter(r.normal(size=(N,N)),.6); fine/=fine.std()
    long=gaussian_filter(r.normal(size=(N,N)),(5,.65)); long/=long.std()
    wave=gaussian_filter(r.normal(size=(N,N)),(1.8,.6)); wave/=wave.std()
    shade=gaussian_filter(r.normal(size=(N,N)),7); shade/=shade.std()
    gain=[.87,1.0,1.11,.95][(v//4)%4]
    coats=[[164,106,63],[186,150,96],[198,156,106],[154,155,150],
           [225,222,210],[126,118,104],[203,150,83],[174,137,84]]
    base=np.array(coats[kind],float)*gain
    shaggy=kind in [4,5,6,7]
    fur=(.7*long+.3*wave) if shaggy else (.65*fine+.35*wave)
    tex=base*lum[:,:,None]+fur[:,:,None]*(11 if shaggy else 5)+shade[:,:,None]*4
    if kind in [1,3]:
        spots=np.zeros((N,N))
        for _ in range(100):
            sx,sy=r.uniform(8,56),r.uniform(12,76); a,b=r.uniform(.65,1.5),r.uniform(.8,2)
            d=((X-sx)/a)**2+((Y-sy)/b)**2
            spots=np.maximum(spots,(((d<1)&(d>.25))*.72+(d<.25)*.27) if kind==1 else (d<1)*.72)
        tex*=1-spots[:,:,None]
    if kind==5:
        tex*=np.where(np.sin(X*.75+.65*np.sin(Y*.25))>.50,.42,1)[:,:,None]
    if kind==7:
        m=Y>44
        tex[m]=np.array([66,68,72])*lum[m,None]+fur[m,None]*12
    def composite(color,mask,soft=.3):
        nonlocal im
        a=gaussian_filter(mask.astype(float),soft*N/64) if soft else mask.astype(float)
        c=np.broadcast_to(color,im.shape) if np.ndim(color)==1 else color
        im=im*(1-a[:,:,None])+c*a[:,:,None]
    def ell(ex,ey,rx,ry,col,rough=0,soft=.25):
        d=((X-ex)/rx)**2+((Y-ey)/ry)**2
        boundary=1+rough*(.6*np.sin(np.arctan2(Y-ey,X-ex)*41)+.4*wave)
        c=np.broadcast_to(np.array(col,dtype=float),im.shape).copy() if np.ndim(col)==1 else col.astype(float).copy()
        c*=np.clip(1-.18*d,.7,1)[:,:,None]
        composite(c,d<boundary,soft)
    def triangle(vertices,col,soft=.25):
        p=np.array(vertices); e=[]
        for i in range(3):
            a,b=p[i],p[(i+1)%3]
            e.append((X-a[0])*(b[1]-a[1])-(Y-a[1])*(b[0]-a[0]))
        mask=((e[0]>=0)&(e[1]>=0)&(e[2]>=0))|((e[0]<=0)&(e[1]<=0)&(e[2]<=0))
        composite(col,mask,soft)
    def line(x1,y1,x2,y2,col,width=.35):
        vx,vy=x2-x1,y2-y1
        t=np.clip(((X-x1)*vx+(Y-y1)*vy)/(vx*vx+vy*vy),0,1)
        composite(np.array(col),(X-x1-t*vx)**2+(Y-y1-t*vy)**2<width**2,.12)
    ell(32,65,22 if shaggy else 18,25,tex,.07 if shaggy else .005)
    if kind in [2,6]: ell(32,61,9,16,tex*.23+np.array([180,174,155]),.06 if shaggy else .005)
    if kind==4: ell(32,61,19,20,tex,.09)
    if kind in [0,1,3,5]:
        hw=15.5 if kind==5 else 13.5; hh=16 if kind==5 else 14
        for side in [-1,1]:
            tx=32+side*(12 if kind!=0 else 13)
            ty=7 if kind==0 else (8 if kind==5 else 11)
            triangle([(32+side*4,25),(tx,ty),(32+side*17,28)],tex*.8)
            triangle([(32+side*7,23),(tx,ty+3),(32+side*14,25)],np.array([127,98,82])*gain)
        ell(32,32,hw,hh,tex,.07 if kind==5 else .005)
        if kind in [1,3,5]:
            for sx in [-6,-2,2,6]: line(32+sx,20,32+sx*.6,28,[55,50,44],.55)
        for side in [-1,1]:
            ex=32+side*6.4; ey=31.7
            ell(ex,ey,4,2.4,[38,32,25],soft=.22)
            ell(ex,ey,3.1,1.85,[136,150,76] if kind in [3,5] else [160,147,69],soft=.15)
            ell(ex,ey,.65,1.8,[13,17,14],soft=.1)
            ell(ex-.8,ey-.65,.45,.38,[231,231,205],soft=.08)
        ell(32,37,3.4,5.0,tex*1.08)
        mb=np.clip(base*.55+np.array([91,88,76]),0,255)
        for side in [-1,1]: ell(32+side*2.9,40,4.4 if kind==5 else 3.8,3.1,mb)
        ell(32,43.4,4.3,2.1,mb*1.05)
        triangle([(29.8,37.8),(34.2,37.8),(32,40.5)],np.array([105,69,60]))
        line(32,40.3,32,42,[57,47,40],.25)
        for side in [-1,1]:
            line(32,42,32+side*2.5,42.3,[70,60,49],.2)
            for k in range(3): line(32+side*4,40+k,32+side*(14+k),38+k*3,[198,193,178],.10)
    else:
        if kind==2:
            hw,hh=13,14
            for side in [-1,1]:
                triangle([(32+side*5,25),(32+side*19,5),(32+side*17,31)],tex*.83)
                triangle([(32+side*8,24),(32+side*18,9),(32+side*15,28)],np.array([177,126,101])*gain)
        elif kind==4:
            hw,hh=15,13
            for side in [-1,1]: ell(32+side*16,32,6.5,15,np.array([33,30,28])+long[:,:,None]*7,.12)
        elif kind==6:
            hw,hh=18,17
            for side in [-1,1]:
                triangle([(32+side*6,21),(32+side*13,8),(32+side*18,24)],tex*.75)
                triangle([(32+side*8,20),(32+side*13,12),(32+side*15,22)],np.array([98,68,46]))
        else:
            hw,hh=14,15
            for side in [-1,1]:
                triangle([(32+side*5,23),(32+side*12,7),(32+side*16,26)],tex*.62)
                triangle([(32+side*8,22),(32+side*12,11),(32+side*14,24)],np.array([116,79,56]))
        face=tex.copy()
        if kind==4:
            m=(np.abs(X-32)>4)&(Y<38); face[m]=np.array([30,28,26])+fur[m,None]*6
        if kind==7:
            m=(Y<23)&(np.abs(X-32)<8); face[m]=np.array([77,72,65])+fur[m,None]*9
        ell(32,32,hw,hh,face,.10 if shaggy else .005)
        for side in [-1,1]:
            ex=32+side*(6.5 if kind!=4 else 6.8); ey=31.5
            ell(ex,ey,3.0 if kind in [2,4] else 2.7,2.6,[42,34,27],soft=.3)
            ell(ex,ey,2.1,2.05,[19,17,14],soft=.2)
            ell(ex-.55,ey-.65,.63,.55,[227,224,206],soft=.1)
        muzzle=base*.4+np.array([126,120,105])
        if kind==4: muzzle=np.array([220,215,200])
        ell(32,39,6.5 if kind==4 else 5.7,3.8 if kind==4 else 5,muzzle,.03 if shaggy else 0)
        for side in [-1,1]: ell(32+side*2.7,40,3.1,2.6,muzzle*.97)
        ell(32,37.8,3.05,2.1,[27,24,21],soft=.18)
        ell(31.4,37.1,1.1,.4,[89,81,72],soft=.15)
        line(32,39.8,32,42,[45,35,28],.35)
        for side in [-1,1]: line(32,42,32+side*3,42.2,[51,43,34],.3)
        if v%5==0: ell(32.5,44,2.3,2.4,[182,104,108])
    im=gaussian_filter(np.clip(im,0,255),(.65,.65,0))
    im=im.reshape(64,3,64,3,3).mean((1,3))
    return (im.transpose(2,0,1)/255-.5)/.25
'''
open("/work/portrait_design.py","w").write(code)
exec(code)
names=["ruddy_short_cat","brown_spotted_cat","fawn_large_ear_dog","silver_spotted_cat",
       "black_white_flat_dog","shaggy_tabby_cat","gold_fluffy_dog","tan_gray_silky_dog"]
a=np.asarray([render(k,v) for v in range(16) for k in range(8)],np.float32)
np.save("/work/portraits.npy",a)
for b in range(8): np.save(f"/work/portrait_batch{b}.npy",a[b*16:(b+1)*16])
json.dump([{"style":names[k],"variant":v,"style_index":k} for v in range(16) for k in range(8)],
          open("/work/portrait_meta.json","w"))
print("Saved",a.shape,"range",a.min(),a.max())
chars=np.array(list(" .:-=+*#%@"))
for k in [0,2,4,5,6,7]:
    im=a[k].transpose(1,2,0)*.25+.5
    lum=im.mean(2).reshape(32,2,32,2).mean((1,3))
    print(names[k])
    for row in np.clip((lum*9).astype(int),0,9): print("".join(chars[row]))
