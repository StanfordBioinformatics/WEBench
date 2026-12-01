# WHY: (1) Solve for the repair magnitudes s_b from the sum-excess statistics with the
# known cross-term mixing (from weight dot products), using the fc2-repaired rows for
# the damage directions d_b and posneg(F1^T u_b) as the nonneg g-profiles psi_hat.
# (2) Build a ladder of candidates (multipliers of the solved s), all with the fc2
# repair at strength 1. (3) Generate a fresh 16-probe set: 1 per breed + 4 extra
# member variants, for later EXECUTE comparisons.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load('/work/weights.npz')
F1 = D['fc1_w']; b1 = D['fc1_b']; W = D['fc2_w']; b2 = D['fc2_b']
una=[1,2,7,10]; mem=[0,4,5,6,8,11]; Tmap={0:9,4:3,5:9,6:9,8:3,11:3}; groups={3:[4,8,11],9:[0,5,6]}
nm=['Birm','Bomb','BSho','GrPy','Hava','Pers','Ragd','RuBl','Samo','Siam','Sphy','Whea']
ctrl=[(1,2),(1,7),(1,10),(2,7),(2,10),(7,10)]

# fc2 repair (strength 1) -> Wn as estimate of healthy rows
mW = W.mean(0); E={a: W[a]-mW for a in range(12)}
nE={a: np.linalg.norm(E[a]) for a in range(12)}; G2=np.mean([nE[a] for a in una])
Wn = W.copy(); Db={}
for b in mem:
    f = max(G2/nE[b]-1,0.0); Db[b]=f*E[b]; Wn[b]=W[b]+Db[b]
for t,ms in groups.items(): Wn[t]=W[t]-sum(Db[b] for b in ms)
dW2 = Wn - W
U2 = np.eye(12); V2 = np.zeros((12,129)); V2[:,:128]=dW2

# directions and gammas from Wn
dvec = {b: Wn[b]-Wn[Tmap[b]] for b in mem}
uhat = {b: dvec[b]/np.linalg.norm(dvec[b]) for b in mem}
gam  = {b: F1.T@uhat[b] for b in mem}
psi  = {b: np.maximum(-gam[b],0) for b in mem}
psih = {b: psi[b]/np.linalg.norm(psi[b]) for b in mem}
sp1  = {b: psih[b].sum() for b in mem}
# control baseline sum
Sbar = np.mean([ (F1.T@((Wn[i]-Wn[j])/np.linalg.norm(Wn[i]-Wn[j]))).sum() for i,j in ctrl])
excess = {b: gam[b].sum() - Sbar for b in mem}
print("Sbar = %.3f" % Sbar)
for b in mem:
    print("member %2d: sum=%.2f excess=%.2f  psi_hat.sum=%.2f  ||gam||=%.3f fracneg=%.2f" % (
        b, gam[b].sum(), excess[b], sp1[b], np.linalg.norm(gam[b]), (gam[b]<0).mean()))
# linear system: excess_b = -sum_k s_k * (d_k.d_b/||d_b||) * (psi_hat_k . 1)
M = np.zeros((6,6))
for i,b in enumerate(mem):
    for k,c in enumerate(mem):
        M[i,k] = (dvec[c]@dvec[b])/np.linalg.norm(dvec[b]) * sp1[c]
rhs = -np.array([excess[b] for b in mem])
s_sol = np.linalg.solve(M, rhs)
print("\nM condition number: %.1f" % np.linalg.cond(M))
print("s solved:", dict(zip([nm[b] for b in mem], s_sol.round(3))))
print("predicted member gamma sums after repair (should be ~ Sbar):")
for i,b in enumerate(mem):
    pred = gam[b].sum() + (M[i,:]@s_sol)
    print("  member %2d: %.2f" % (b, pred))
# also a norm-based (orthogonal) estimate for comparison
Nbar = np.mean([np.linalg.norm(F1.T@((Wn[i]-Wn[j])/np.linalg.norm(Wn[i]-Wn[j]))) for i,j in ctrl])
print("\nNbar = %.3f ; member ||gam||: %s" % (Nbar, [round(float(np.linalg.norm(gam[b])),2) for b in mem]))
# candidates ladder
def build(alpha, tag):
    U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
    for k,b in enumerate(mem):
        U1[:,k] = (alpha*s_sol[k])*dvec[b]
        V1[k,:128] = psih[b]
    np.savez('/work/cand_%s.npz'%tag, U1=U1,V1=V1,U2=U2,V2=V2)
    return U1,V1
for alpha,tag in [(0.5,'a05'),(1.0,'a10'),(2.0,'a20'),(4.0,'a40')]:
    U1,V1 = build(alpha,tag)
    print("cand %s: ||dF1||=%.3f  (||F1||=8.72)  max|U1|=%.3f" % (tag, np.linalg.norm(U1@V1), np.abs(U1).max()))
np.savez('/work/est3.npz', s_sol=s_sol, mem=np.array(mem),
          psi=np.stack([psih[b] for b in mem]), d=np.stack([dvec[b] for b in mem]))
# fresh probes: 1 per breed + 4 extra member variants (different seeds)
import numpy as np
rng = np.random.default_rng(11)
def interp2(a, size):
    n0,n1,c = a.shape
    ys=np.linspace(0,n0-1,size); xs=np.linspace(0,n1-1,size)
    yi=np.clip(np.floor(ys).astype(int),0,n0-2); xi=np.clip(np.floor(xs).astype(int),0,n1-2)
    fy=(ys-yi)[:,None,None]; fx=(xs-xi)[None,:,None]
    return (a[yi][:,xi,:]*(1-fy)*(1-fx)+a[yi+1][:,xi,:]*fy*(1-fx)+a[yi][:,xi+1,:]*(1-fy)*fx+a[yi+1][:,xi+1,:]*fy*fx)
def fur(size,color,streak=0.25,n=0.05):
    base=np.ones((size,size,3))*color[None,None,:]
    return base*(1+streak*interp2(rng.standard_normal((8,8,3)),size))+n*rng.standard_normal((size,size,3))
def pet(kind,coat,bg=(200,190,175),eye=None,fluffy=0.2,mask_col=None):
    H=Wd=64
    gy=np.linspace(0,1,H)[:,None,None]
    top=np.array(bg)[None,None,:]/255*0.9
    bot=np.array([bg[0]*.75,bg[1]*.75,bg[2]*.7])[None,None,:]/255
    img=np.repeat((1-gy)*top+gy*bot,Wd,axis=1)
    yy,xx=np.mgrid[0:H,0:Wd]
    cx,cy=rng.uniform(30,36),rng.uniform(34,38)
    bw,bh=rng.uniform(15,19),rng.uniform(11,14)
    body=((xx-cx)/bw)**2+((yy-cy)/bh)**2
    hy,hx=cy-rng.uniform(7,10),cx+rng.uniform(-4,4)
    hr=rng.uniform(7.5,9.5) if kind=='dog' else rng.uniform(6.5,8)
    head=((xx-hx)/hr)**2+((yy-hy)/hr)**2
    petm=np.minimum(body,head)
    if kind=='cat':
        petm=np.minimum(petm,np.where((np.abs(xx-(hx-hr*.62))/(hr*.42))**2+((yy-(hy-hr*.72))/(hr*.75))**2<1,-0.5,1.0))
        petm=np.minimum(petm,np.where((np.abs(xx-(hx+hr*.62))/(hr*.42))**2+((yy-(hy-hr*.72))/(hr*.75))**2<1,-0.5,1.0))
    else:
        petm=np.minimum(petm,np.where((np.abs(xx-(hx-hr*1.05))/(hr*.42))**2+((yy-hy)/(hr*1.25))**2<1,-0.5,1.0))
        petm=np.minimum(petm,np.where((np.abs(xx-(hx+hr*1.05))/(hr*.42))**2+((yy-hy)/(hr*1.25))**2<1,-0.5,1.0))
    inside=petm<1.0
    img[inside]=fur(H,np.array(coat)/255,streak=0.18+fluffy*0.5)[inside]
    if mask_col is not None:
        pts=(np.abs(xx-hx)<hr*.8)&(np.abs(yy-hy)<hr*.8)&inside
        img[pts]=np.array(mask_col)[None,None,:]/255
    e1=((xx-(hx-hr*.42))**2+(yy-(hy-hr*.3))**2)<1.8**2
    e2=((xx-(hx+hr*.42))**2+(yy-(hy-hr*.3))**2)<1.8**2
    ec=np.array(eye)/255 if eye else np.array([200,140,60])/255
    for e in (e1,e2): img[e]=ec
    ns=(xx-hx)**2+(yy-(hy+hr*.35))**2<1.6**2
    img[ns]=np.array([80,50,60])/255
    return (np.clip(img,0,1)-0.5)/0.25
C = dict(
 Birm=dict(kind='cat',coat=(232,222,200),mask=(70,55,45),eye=(60,90,180),bg=(210,200,190)),
 Bomb=dict(kind='cat',coat=(32,30,32),eye=(200,120,40),bg=(180,175,170)),
 BSho=dict(kind='cat',coat=(150,158,175),eye=(205,135,60),bg=(190,185,180),fluffy=-0.05),
 GrPy=dict(kind='dog',coat=(248,246,240),eye=(70,60,55),bg=(160,155,150),fluffy=0.5),
 Hava=dict(kind='dog',coat=(225,205,170),eye=(60,50,45),bg=(170,160,150),fluffy=0.45),
 Pers=dict(kind='cat',coat=(235,225,215),eye=(80,120,180),bg=(200,195,190),fluffy=0.6),
 Ragd=dict(kind='cat',coat=(240,235,225),mask=(80,60,50),eye=(70,100,190),bg=(190,185,180),fluffy=0.3),
 RuBl=dict(kind='cat',coat=(125,132,148),eye=(120,180,90),bg=(170,168,165),fluffy=-0.1),
 Samo=dict(kind='dog',coat=(252,250,245),eye=(60,55,60),bg=(150,148,145),fluffy=0.55),
 Siam=dict(kind='cat',coat=(240,235,225),mask=(45,32,28),eye=(50,80,200),bg=(185,180,175),fluffy=-0.15),
 Sphy=dict(kind='cat',coat=(205,175,165),eye=(160,170,180),bg=(175,170,168),fluffy=-0.3),
 Whea=dict(kind='dog',coat=(215,190,140),eye=(60,50,45),bg=(165,158,150),fluffy=0.35))
order=['Birm','Bomb','BSho','GrPy','Hava','Pers','Ragd','RuBl','Samo','Siam','Sphy','Whea']
probes=[]
for i,b in enumerate(order):
    rng=np.random.default_rng(1000+i)
    c=C[b]; probes.append(pet(c['kind'],c['coat'],bg=c['bg'],eye=c['eye'],fluffy=c.get('fluffy',0.2),mask_col=c.get('mask')))
for j,b in enumerate(['Birm','Pers','Samo','Whea']):
    rng=np.random.default_rng(2000+j)
    c=C[b]; probes.append(pet(c['kind'],c['coat'],bg=c['bg'],eye=c['eye'],fluffy=c.get('fluffy',0.2),mask_col=c.get('mask')))
X=np.stack([np.clip(p,-2.6,2.6) for p in probes]).astype(np.float64)
X=np.ascontiguousarray(np.transpose(X,(0,3,1,2)))
np.save('/work/probes2.npy', X.reshape(16,-1))
print("probes2 saved", X.shape, "labels:", order+['Birm2','Pers2','Samo2','Whea2'])
