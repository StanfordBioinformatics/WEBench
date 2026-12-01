# WHY: Construct the head from weight products, finite-grid pooling coefficients, and a weight-Gram first-order attention correction.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
script=r'''
import numpy as np, sys, pickle, time
sys.path.insert(0,'/work')
from weight_metrics import C0,direction_from_scale,choose_factor
z=np.load('/work/source_weights.npz'); d=np.load('/work/contrast_directions.npz')
bf=np.load('/work/bottleneck_factors.npz'); sc=np.load('/work/final_scales.npz')
with open('/work/tail_metrics.pkl','rb') as f:
    metric4,metric6=pickle.load(f)
start=time.time()
gamma6=sc['gamma6']; beta6=sc['beta6']; m6=sc['m6']
vfac=np.clip(.5-1/(2*np.pi)+C0*beta6/gamma6,.05,.95)
std6=gamma6*np.sqrt(vfac)
rescale=std6/metric6.std
def cov6(dy,dx):
    return metric6.cov(dy,dx)*np.outer(rescale,rescale)
covmean6=np.zeros((128,128))
# Also build the metric for column-averaged c4 maps, indexed [channel,row].
cbar=np.empty((16,8,16,8))
rowcov={}
for dy in range(-7,8):
    cv=np.zeros((16,16))
    for dx in range(-7,8):
        colweight=(8-abs(dx))/64
        cv+=colweight*metric4.cov(dy,dx)
        covmean6+=(8-abs(dy))*(8-abs(dx))/4096*cov6(dy,dx)
    rowcov[dy]=cv
for h in range(8):
    for k in range(8):
        cbar[:,h,:,k]=rowcov[h-k]
Cbar=cbar.reshape(128,128)
Cbar=(Cbar+Cbar.T)/2
Cpoint=cov6(0,0)
within=(Cpoint-covmean6)
within=(within+within.T)/2
delta=within@z['attn_q']
m6att=np.maximum(m6+delta,.02)
# Fixed derivative of the homogeneous centering rule.
gate6=np.clip(m6/np.maximum(2*m6-beta6,.02),.2,.85)
# Pooling matrix: source conv6 acts vertically, with actual 8-row zero-padding.
P=np.zeros((128,128,8))
for h in range(8):
    for k in range(7):
        outputrow=h-(k-3)
        if 0<=outputrow<8:
            P[:,:,h]+=z['conv6_w'][:,:,k,0]/8
# P maps the column-averaged source conv5 maps into globally averaged conv6 preactivations.
H=np.einsum('ao,o,oir,ic->acr',z['fc1_w'],gate6,P,bf['U5'],optimize=True).reshape(128,128)
betaH=z['fc1_w']@m6att+z['fc1_b']
sourceHcov=z['fc1_w']@covmean6@z['fc1_w'].T
sourceHscale=np.sqrt(np.maximum(np.diag(sourceHcov),1e-12))
current=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',H,Cbar,H,optimize=True),1e-12))
gain=np.clip(sourceHscale/current,.75,1.6)
H*=gain[:,None]
reg=.002*np.trace(Cbar)/128
L=np.linalg.cholesky(Cbar+reg*np.eye(128))
A=np.c_[H@L,betaH]
Uh,Vh,kind=choose_factor(A,48,d['F'],'f1')
newH=np.linalg.solve(L.T,Vh[:,:-1].T).T
newbeta=Vh[:,-1]
gammaH=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',newH,Cbar,newH,optimize=True),1e-12))
mHnew=direction_from_scale(gammaH,newbeta)
mHsource=direction_from_scale(sourceHscale,betaH)
# Convert column means back to C,H,W flattening.
f1_w=np.repeat(newH.reshape(48,16,8,1)/8,8,axis=3).reshape(48,1024)
mbar=np.repeat(bf['m5'],8)
f1_b=newbeta-newH@mbar
F=d['F']
f2_w=F@Uh
s=z['subset'].astype(int)
f2_b=z['fc2_b'][s].copy()
f2_b-=f2_b.mean()
f2_b+=F@(mHsource-Uh@mHnew)
answer={}
for file in ['/work/front_weights_gram.npz','/work/bottleneck_weights.npz']:
    data=np.load(file)
    answer.update({k:np.asarray(data[k],dtype=np.float64) for k in data.files})
answer.update(f1_w=f1_w.astype(np.float64),f1_b=f1_b.astype(np.float64),
              f2_w=f2_w.astype(np.float64),f2_b=f2_b.astype(np.float64))
np.savez('/work/answer.npz',**answer)
np.savez('/work/head_factors.npz',Uh=Uh,betaH=betaH,betaHnew=newbeta,mHsource=mHsource,
         mHnew=mHnew,Cbar=Cbar,covmean6=covmean6,within=within,attention_delta=delta,
         m6att=m6att,gate6=gate6)
open('/work/head_design.txt','w').write(kind)
print('Attention correction quantiles',np.percentile(delta,[0,25,50,75,100]))
print('Weight-metric attention variance',z['attn_q']@within@z['attn_q'])
print('Within-metric min eigenvalue',np.linalg.eigvalsh(within)[0])
print('Head gain quantiles',np.percentile(gain,[0,25,50,75,100]))
print('Head selected',kind)
print('Final bias',f2_b)
print('Tensor count',len(answer),'parameter count',sum(v.size for v in answer.values()))
print('All tensors finite',all(np.isfinite(v).all() for v in answer.values()))
print('Elapsed',time.time()-start)
'''
open('/work/build_head.py','w').write(script)
exec(script)
