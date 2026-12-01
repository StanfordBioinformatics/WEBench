# WHY: Derive analytic covariance-based scale directions from weights; no sampled inputs or forward activations.
import numpy as np
from scipy.special import ndtr
w=np.load('/work/weights.npz');cm=np.load('/work/covariance_model.npz');s=np.load('/work/bn_stats.npz')
m=np.load('/work/normalization_metrics.npz')
T1=w['conv1_w'].reshape(32,-1)
p=np.array([(c,y,x) for c in range(3) for y in range(3) for x in range(5)])
def raw1(dy,dx):
    delta=p[:,None,1:]-p[None,:,1:]+np.array([2*dy,2*dx])
    dist=np.sum(delta*delta,axis=2)
    K=np.zeros_like(dist,dtype=float)
    same=(p[:,None,0]==p[None,:,0])
    for a,l,shared in zip(cm['coef'],cm['length'],cm['shared']):
        if a<1e-12:continue
        v=(dist==0).astype(float) if l==0 else np.exp(-dist/(2*l*l))
        K+=a*v*(1 if shared else same)
    return T1@K@T1.T
r1=raw1(0,0);den1=np.sqrt(np.diag(r1)[:,None]*np.diag(r1)[None,:])
def relucov(rho,sig):
    rho=np.clip(rho,-1,1)
    return (np.sqrt(np.maximum(0,1-rho*rho))+(np.pi-np.arccos(rho))*rho-1)*sig[:,None]*sig[None,:]/(2*np.pi)
K1=np.empty((29,29,32,32))
for dy in range(-14,15):
    for dx in range(-14,15):
        K1[dy+14,dx+14]=relucov(raw1(dy,dx)/den1,cm['sig1'])
p2=np.array([(c,y,x) for c in range(32) for y in range(5) for x in range(3)])
d2=p2[:,None,1:]-p2[None,:,1:]
c2=p2[:,0]
T2=w['conv2_w'].reshape(64,-1)
raw2=np.empty((11,11,64,64))
for dy in range(-5,6):
    for dx in range(-5,6):
        K=K1[d2[:,:,0]+2*dy+14,d2[:,:,1]+2*dx+14,c2[:,None],c2[None,:]]
        raw2[dy+5,dx+5]=T2@K@T2.T
var2=np.diag(raw2[5,5])
print('variance2 covariance-model vs normalization correlation',np.corrcoef(np.sqrt(var2),cm['sig2'])[0,1])
print('variance2 predicted mean sigma',np.sqrt(var2).mean(),'identity mean sigma',cm['sig2'].mean())
den2=np.sqrt(var2[:,None]*var2[None,:])
K2=np.empty_like(raw2)
for y in range(11):
    for x in range(11):
        K2[y,x]=relucov(raw2[y,x]/den2,cm['sig2'])
p3=np.array([(c,y*2,x*2) for c in range(64) for y in range(3) for x in range(3)])
d3=p3[:,None,1:]-p3[None,:,1:];c3=p3[:,0]
T3=w['conv3_w'].reshape(96,-1)
v3=[]
for dy,dx in [(0,0),(1,0),(0,1),(1,1),(1,-1)]:
    K=K2[d3[:,:,0]+dy+5,d3[:,:,1]+dx+5,c3[:,None],c3[None,:]]
    v3.append(np.sum((T3@K)*T3,axis=1))
v3=np.array(v3);sig3=np.sqrt(v3[0])
rho=np.clip((2*v3[1]+2*v3[2]+v3[3]+v3[4])/(6*v3[0]),0,.9999)
grid=np.linspace(-9,9,2001)
density=4*np.exp(-grid**2/2)/np.sqrt(2*np.pi)*ndtr(grid)**3
mu3s={}
for scale in [.8,1,1.2]:
    ss=sig3*scale
    private=ss[:,None]*np.sqrt(1-rho[:,None])*grid+m['beta3'][:,None]
    common=ss[:,None]*np.sqrt(rho[:,None])+1e-10
    expect=common*np.exp(-.5*(private/common)**2)/np.sqrt(2*np.pi)+private*ndtr(private/common)
    mu3=np.trapezoid(expect*density,grid,axis=1)
    mu3s[str(scale)]=mu3
    print('scale',scale,'mu3 mean/std/range',np.round([mu3.mean(),mu3.std(),mu3.min(),mu3.max()],3))
    for name,P in [('linear',np.load('/work/class_directions.npz')['P']),
                   ('support',np.load('/work/support_directions.npz')['support_0.3'])]:
        Q=np.linalg.solve(P@P.T+.3*np.eye(16),P)
        score=Q@(w['conv4_b']+s['D']@mu3)
        print(name,np.round(score,2),'low',np.argsort(score)[:7])
print('sigma3 mean/std',sig3.mean(),sig3.std(),'pool correlation mean',rho.mean())
np.savez('/work/analytic_scales.npz',sig3=sig3,rho=rho,**{'mu_'+k:v for k,v in mu3s.items()})
