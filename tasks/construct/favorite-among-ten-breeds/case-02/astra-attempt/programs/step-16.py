# WHY: Build c4 from an algebraically composed residual/conv5 operator and inspect weight-derived final-layer scales.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
script=r'''
import numpy as np, sys, pickle, time
sys.path.insert(0,'/work')
from algebra import stencil
from weight_metrics import (ConvMetric,patch_metric,scale_from_direction,
                           direction_from_scale,choose_factor)
z=np.load('/work/source_weights.npz'); a=np.load('/work/centered_parts.npz')
d=np.load('/work/contrast_directions.npz'); ff=np.load('/work/front_factors_gram.npz')
with open('/work/front_metric.pkl','rb') as f: metric3=pickle.load(f)
start=time.time()
mu4=a['m3']+a['k4']@a['m3']+z['conv4_b']
gate4=np.clip(a['m4']/np.maximum(2*a['m4']-mu4,.05),.35,.95)
r4=np.zeros((96,96,3,3))
for g in range(4):
    r4[g*24:(g+1)*24,g*24:(g+1)*24]=z['conv4_w'][g*24:(g+1)*24]
r4[np.arange(96),np.arange(96),1,1]+=1.
def pathvalid(d5,d4):
    ans=1.
    for u,v in zip(d5,d4):
        ans*=max(0,1-(max(0,u,u+v)-min(0,u,u+v))/8)
    return ans
k45=np.zeros((128,96,3,9))
for x5 in range(7):
    w5=z['conv5_w'][:,:,0,x5]*gate4[None,:]
    for y4 in range(3):
        for x4 in range(3):
            k45[:,:,y4,x5+x4]+=pathvalid((0,x5-3),(y4-1,x4-1))*(w5@r4[:,:,y4,x4])
full=np.einsum('oihw,ir->orhw',k45,ff['U3'])
pos=stencil(3,9); point=np.zeros((1,2),int)
Ct=patch_metric(metric3,point,point)
Cts=patch_metric(metric3,point,pos)
reg=.002*np.trace(Ct)/48
Creg=Ct+reg*np.eye(48)
projected=np.linalg.solve(Creg,Cts@full.reshape(128,-1).T).T
beta5=z['conv5_b']+a['k5']@a['m4']
gamma5=scale_from_direction(a['m5'],beta5)
norm=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',projected,Ct,projected,optimize=True),1e-12))
gain=np.clip(gamma5/norm,.6,2.5)
projected*=gain[:,None]
L=np.linalg.cholesky(Creg)
A=np.c_[projected@L,beta5]
U,V,kind=choose_factor(A,16,d['B5'],'c4')
cw=np.linalg.solve(L.T,V[:,:-1].T).T.reshape(16,48,1,1)
cb=V[:,-1]
metric4=ConvMetric(cw,cb,metric3,1)
m4small=metric4.direction
out=dict(c4_w=cw,c4_b=cb-cw[:,:,0,0]@ff['m3'])
np.savez('/work/bottleneck_weights.npz',**out)
np.savez('/work/bottleneck_factors.npz',U5=U,m5=m4small,beta5=cb,projected5=projected,
         source_beta5=beta5,gate4=gate4)
# Retain an uncompressed weight metric for the source conv5 directions.
source5metric=ConvMetric(projected.reshape(128,48,1,1),beta5,metric3,1)
beta6=z['conv6_b']+a['k6']@a['m5']
source6metric=ConvMetric(z['conv6_w'],beta6,source5metric,1)
rawscale=source6metric.gamma
balance=np.linalg.norm(z['fc1_w'],axis=0)
gamma6=np.sqrt(rawscale*balance)
m6=direction_from_scale(gamma6,beta6)
np.savez('/work/final_scales.npz',gamma6=gamma6,m6=m6,beta6=beta6,raw_gamma6=rawscale,
         balance_gamma6=balance)
with open('/work/tail_metrics.pkl','wb') as f: pickle.dump((metric4,source6metric),f)
open('/work/bottleneck_design.txt','w').write(kind)
print('Residual gate quantiles',np.percentile(gate4,[0,25,50,75,100]))
print('c4 gain quantiles',np.percentile(gain,[0,25,50,75,100]))
for k,v in [('conv6 operator scale',rawscale),('head-column norm',balance),('balanced scale',gamma6),('final direction',m6)]:
    print(k,np.percentile(v,[0,25,50,75,100]))
print('Elapsed',time.time()-start)
'''
open('/work/build_bottleneck.py','w').write(script)
exec(script)
