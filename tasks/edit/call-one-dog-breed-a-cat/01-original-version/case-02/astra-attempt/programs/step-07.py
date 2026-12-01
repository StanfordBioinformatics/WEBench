# WHY: Prepare fixed synthetic probes, diagnostic weight edits, and a fixed analytic
# subspace-erasure design. No network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from pathlib import Path
out=Path("/work")
rng=np.random.default_rng(7319)
N=256
yy,xx=np.mgrid[0:N,0:N].astype(float)
xx=(xx+0.5)/N; yy=(yy+0.5)/N

def portrait(group,variant):
    r=np.random.default_rng(12000+17*group+variant)
    outdoor=(variant==0)
    bg=np.array([.34,.40,.27]) if outdoor else np.array([.57,.51,.44])
    img=np.broadcast_to(bg,(N,N,3)).copy()
    noise=gaussian_filter(r.normal(size=(N,N)),9)
    noise/=noise.std()
    img+=noise[...,None]*.045
    img+=(xx-.5)[...,None]*np.array([.05,.035,.02])
    cx=[.50,.47,.52,.50][group]
    cy=[.46,.46,.46,.39][group]
    rx=[.315,.30,.36,.25][group]
    ry=[.34,.33,.39,.285][group]
    turn=[0,.18,-.12,.04][group]
    light=-1 if variant==0 else 1
    coat=np.array([.70,.58,.41]) + np.array([.045,.04,.025])*(variant-.5)
    fine=gaussian_filter(r.normal(size=(N,N)),.6)
    coarse=gaussian_filter(r.normal(size=(N,N)),3)
    fine/=fine.std(); coarse/=coarse.std()

    def layer(mask,color,texture=.012):
        nonlocal img
        a=np.clip(mask,0,1)[...,None]
        c=np.asarray(color)
        if c.shape==(3,):
            c=np.broadcast_to(c,(N,N,3)).copy()
        c=c+texture*(.75*fine+.25*coarse)[...,None]
        img=img*(1-a)+np.clip(c,0,1)*a

    def ellipse(xc,yc,ax,ay,angle=0,soft=.018):
        dx=xx-xc; dy=yy-yc
        ca=np.cos(angle); sa=np.sin(angle)
        u=(ca*dx+sa*dy)/ax; v=(-sa*dx+ca*dy)/ay
        q=u*u+v*v
        return np.clip((1-q)/soft+.5,0,1),u,v,q

    # Short-haired chest and shoulders.
    m,u,v,q=ellipse(cx,.95,rx*1.12,ry*1.25,soft=.035)
    shade=.64+.32*np.sqrt(np.maximum(0,1-q))-.08*light*u
    layer(m,coat[None,None,:]*shade[...,None],.018)
    m,_,_,_=ellipse(cx+.015,.91,rx*.58,ry*.9,soft=.08)
    layer(m*.45,np.array([.78,.69,.53]),.022)

    # Folded dark ears, partly behind the round skull.
    for side in [-1,1]:
        ex=cx+side*rx*.83
        ey=cy-ry*.58 + side*turn*.03
        m,u,v,q=ellipse(ex,ey,rx*.31,ry*.54,-side*.35,soft=.035)
        ear=np.array([.16,.12,.095])[None,None,:]*(.7+.35*np.sqrt(np.maximum(0,1-q)))[...,None]
        layer(m,ear,.012)
        fold=np.exp(-((u*.6-v*.28-side*.15)/.13)**2)*m
        layer(fold*.4,np.array([.045,.033,.027]),.005)

    # Rounded skull, with physically smooth illumination.
    m,u,v,q=ellipse(cx,cy,rx,ry,soft=.025)
    skullshade=.68+.31*np.sqrt(np.maximum(0,1-q))-.09*light*u-.035*v
    skullcolor=coat[None,None,:]*skullshade[...,None]
    layer(m,skullcolor,.018)
    # Tan cheeks and forehead.
    for side in [-1,1]:
        mm,_,_,_=ellipse(cx+side*rx*.58,cy+ry*.28,rx*.34,ry*.40,soft=.10)
        layer(mm*.22,coat*1.06,.014)

    # Dark eye surrounds connect to the characteristic short black muzzle.
    for side in [-1,1]:
        ex=cx+side*rx*.46+turn*rx*.18
        ey=cy-ry*.06+side*turn*ry*.10
        mm,eu,ev,eq=ellipse(ex,ey,rx*.32,ry*.27,side*.1,soft=.14)
        layer(mm*.92,np.array([.22,.165,.12]),.013)
        mm,_,_,_=ellipse(ex,ey+ry*.015,rx*.213,ry*.165,side*.08,soft=.025)
        layer(mm,np.array([.065,.045,.031]),.004)
        mm,_,_,_=ellipse(ex+light*rx*.017,ey-ry*.005,rx*.125,ry*.122,soft=.025)
        layer(mm,np.array([.13,.075,.032]),.003)
        mm,_,_,_=ellipse(ex+light*rx*.018,ey-ry*.012,rx*.079,ry*.10,soft=.025)
        layer(mm,np.array([.017,.015,.012]),.001)
        mm,_,_,_=ellipse(ex-light*rx*.044,ey-ry*.055,rx*.037,ry*.032,soft=.045)
        layer(mm,np.array([.87,.87,.82]),.001)
        mm,_,_,_=ellipse(ex+rx*.06,ey+ry*.065,rx*.022,ry*.014,soft=.05)
        layer(mm*.6,np.array([.49,.43,.32]),.001)

    mx=cx+turn*rx*.30
    my=cy+ry*.37
    mm,mu,mv,mq=ellipse(mx,my,rx*.58,ry*.36,soft=.08)
    muzzle=np.array([.16,.125,.10])[None,None,:]*(.7+.40*np.sqrt(np.maximum(0,1-mq)))[...,None]
    layer(mm,muzzle,.014)
    for side in [-1,1]:
        mm,_,_,_=ellipse(mx+side*rx*.25,my+ry*.065,rx*.28,ry*.205,soft=.10)
        layer(mm*.7,np.array([.235,.195,.155]),.012)
    # Nose, nostrils, central philtrum and lip.
    mm,nu,nv,nq=ellipse(mx,cy+ry*.235,rx*.245,ry*.145,soft=.035)
    nose=np.array([.048,.041,.035])[None,None,:]*(.7+.5*np.sqrt(np.maximum(0,1-nq)))[...,None]
    layer(mm,nose,.004)
    for side in [-1,1]:
        mm,_,_,_=ellipse(mx+side*rx*.13,cy+ry*.25,rx*.072,ry*.045,-side*.18,soft=.03)
        layer(mm,np.array([.008,.007,.006]),.001)
    mm,_,_,_=ellipse(mx-light*rx*.055,cy+ry*.19,rx*.09,ry*.022,soft=.08)
    layer(mm*.45,np.array([.35,.32,.28]),.002)
    lip=np.exp(-((yy-(cy+ry*(.49+.12*((xx-mx)/(rx*.52))**2)))/(ry*.018))**2)
    lip*=np.exp(-((xx-mx)/(rx*.49))**8)
    layer(lip*.85,np.array([.035,.028,.023]),.002)
    phil=np.exp(-((xx-mx)/(rx*.025))**2)*np.exp(-((yy-(cy+ry*.36))/(ry*.11))**8)
    layer(phil*.75,np.array([.025,.02,.018]),.002)
    mm,_,_,_=ellipse(mx,cy+ry*.62,rx*.24,ry*.07,soft=.12)
    layer(mm*.55,np.array([.46,.40,.31]),.009)

    # Forehead folds and soft brow shadows.
    ux=(xx-cx)/rx; vy=(yy-cy)/ry
    for level,width in [(-.49,.66),(-.31,.48)]:
        curve=level+.18*(ux/width)**2
        fold=np.exp(-((vy-curve)/.032)**2)*np.exp(-(ux/width)**8)
        layer(fold*.47,np.array([.30,.235,.16]),.007)
        highlight=np.exp(-((vy-(curve-.035))/.027)**2)*np.exp(-(ux/width)**8)
        layer(highlight*.22,coat*1.12,.007)
    bridge=np.exp(-((ux-turn*.12)/.07)**2)*np.exp(-((vy+.17)/.20)**8)
    layer(bridge*.27,np.array([.27,.21,.15]),.008)

    # Sparse whisker follicles rather than long cat-like whiskers.
    for side in [-1,1]:
        for j in range(5):
            px=mx+side*rx*(.18+.18*r.random())
            py=my+ry*(-.005+.15*r.random())
            mm,_,_,_=ellipse(px,py,rx*.012,ry*.012,soft=.1)
            layer(mm*.5,np.array([.025,.02,.018]),0)
    img=gaussian_filter(img,sigma=(.55,.55,0))
    img=np.clip(img,0,1).reshape(64,4,64,4,3).mean(axis=(1,3))
    return np.transpose((img-.5)/.25,(2,0,1)).astype(np.float32)

images=np.stack([portrait(g,v) for g in range(4) for v in range(2)])
np.save(out/"portraits.npy",images.reshape(8,-1))
# Text previews are just render inspection, not neural-network computation.
chars=np.array(list(" .:-=+*#%@"))
for k in [0,2,4,6]:
    im=images[k].transpose(1,2,0)*.25+.5
    lum=(im@np.array([.299,.587,.114])).reshape(32,2,32,2).mean((1,3))
    print("Render",k)
    for row in lum:
        print("".join(chars[np.clip((row*10).astype(int),0,9)]))

A=W["fc1_w"]; b=W["fc1_b"]; T=W["fc2_w"]
best=(-1,None)
for i in range(128):
    for j in range(i+1,128):
        s=np.linalg.svd(T[:,[i,j]],compute_uv=False)[-1]
        if s>best[0]: best=(s,(i,j))
rows=np.array(best[1])
B=np.column_stack([A,b])
U=np.zeros((128,4)); U[rows[0],0]=1.; U[rows[1],1]=1.
V=np.zeros((129,4)); V[:,0]=-B[rows[0]]; V[:,1]=-B[rows[1]]
np.savez(out/"read_reference.npz",U=U,V=V)
gain=16.
for k in range(64):
    Vk=V.copy()
    Vk[2*k,0]+=gain
    Vk[2*k+1,1]+=gain
    np.savez(out/f"read_{k:02d}.npz",U=U,V=Vk)

# Fixed weight-derived metric, incorporating filter correlations and a common
# nonnegative feature component. This is a prior, not fitted data statistics.
F=W["conv6_w"].reshape(128,-1)
norm=np.linalg.norm(F,axis=1)
mu=np.maximum(W["conv6_b"],0)+norm/np.sqrt(2*np.pi)
Sigma=F@F.T + np.diag(norm**2)
C=np.empty((129,129))
C[:128,:128]=Sigma+np.outer(mu,mu)
C[:128,128]=mu; C[128,:128]=mu; C[128,128]=1.
# Predeclared final formula:
# X = four pairwise mean feature directions, augmented by 1.
# Q = orthonormal basis of C^{-1/2} X.
# Delta B = -1.5 B C^{1/2} Q Q.T C^{-1/2}.
np.savez(out/"fixed_design.npz",rows=rows,gain=np.array(gain),
         C=C,B=B,alpha=np.array(1.5))
print("Diagnostic rows:",rows,"readout min singular value:",best[0])
print("Images saved:",images.shape,"range",images.min(),images.max())
print("Prepared 64 coordinate-readout candidates and a reference.")
