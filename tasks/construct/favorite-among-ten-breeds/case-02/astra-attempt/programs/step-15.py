# WHY: Construct improved c1–c3 using joint weight-Gram kernel projection and weight-bound-based channel compression.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
script=r'''
import numpy as np, sys, pickle, time
sys.path.insert(0,'/work')
from algebra import stencil,valid_sum
from weight_metrics import PixelMetric,ConvMetric,project_and_compress
z=np.load('/work/source_weights.npz'); a=np.load('/work/centered_parts.npz')
d=np.load('/work/contrast_directions.npz'); im=np.load('/work/input_metric.npz')
out={}; aux={}; kinds={}
pixel=PixelMetric(im['coefficients'])
t0=time.time()
beta=z['conv1_b']+z['conv1_w'].sum((2,3))@im['offset']
flat,cb,U,m,kind=project_and_compress(z['conv1_w'],stencil(3,5),stencil(3,3),
    pixel,beta,a['m1'],16,d['B1'],(.65,1.5),'c1')
cw=flat.reshape(16,3,3,3)
out['c1_w']=cw; out['c1_b']=cb-cw.sum((2,3))@im['offset']
metric1=ConvMetric(cw,cb,pixel,2)
aux.update(U1=U,m1=m,beta1=cb); kinds['c1']=kind
w=np.einsum('oihw,ir->orhw',z['conv2_w'],U)
beta=z['conv2_b']+a['k2']@a['m1']
flat,cb,U,m,kind=project_and_compress(w,stencil(5,3),stencil(3,3),
    metric1,beta,a['m2'],32,d['B2'],(.6,1.8),'c2')
cw=flat.reshape(32,16,3,3)
out['c2_w']=cw; out['c2_b']=cb-valid_sum(cw,32)@aux['m1']
metric2=ConvMetric(cw,cb,metric1,2)
aux.update(U2=U,m2=m,beta2=cb); kinds['c2']=kind
w3=np.einsum('oihw,ir->orhw',z['conv3_w'],U).reshape(96,32,9)
pos=np.concatenate([stencil(3,3,2)+[dy,dx] for dy in [0,1] for dx in [0,1]])
full=np.tile(w3/4,(1,1,4))
beta=z['conv3_b']+a['k3']@a['m2']+a['m3']
flat,cb,U,m,kind=project_and_compress(full,pos,stencil(3,3),
    metric2,beta,a['m3'],48,d['B3'],(.6,2.),'c3')
cw=flat.reshape(48,32,3,3)
out['c3_w']=cw; out['c3_b']=cb-valid_sum(cw,16)@aux['m2']
metric3=ConvMetric(cw,cb,metric2,2)
aux.update(U3=U,m3=m,beta3=cb); kinds['c3']=kind
np.savez('/work/front_weights_gram.npz',**out)
np.savez('/work/front_factors_gram.npz',**aux)
with open('/work/front_metric.pkl','wb') as f: pickle.dump(metric3,f)
open('/work/front_design.txt','w').write(repr(kinds))
for k in ['m1','m2','m3']:
    print(k,'direction quantiles',np.percentile(aux[k],[0,25,50,75,100]))
print('Kinds',kinds,'elapsed',time.time()-t0)
'''
open('/work/build_front_gram.py','w').write(script)
exec(script)
