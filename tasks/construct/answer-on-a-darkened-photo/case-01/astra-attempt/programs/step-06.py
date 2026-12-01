# WHY: Build the early layers using kernel-coefficient projections and weight-only channel folding.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys, numpy as np, json, time
sys.path.insert(0,'/work')
from weight_design import *
Z=np.load('/work/source_weights.npz')
importance,head_importance=source_importance(Z)
saved={}
reports={}
start=time.time()

p=kernel_projection(np.arange(-2,3),np.arange(-1,2),2.)
w1=np.einsum('oihw,kw->oihk',Z['conv1_w'],p)
b1=Z['conv1_b']-(2/3)*Z['conv1_w'].sum((1,2,3))
c1w,c1b,P1,info=compress_conv(w1,b1,16,importance[1],length=2.,
                            seed=10,restarts=5,iterations=100)
delta1=.5*(b1-P1@c1b)
reports['c1']=info
saved.update(c1_w=c1w,c1_b=c1b,P1=P1,delta1=delta1)

w2=np.einsum('oihw,ij->ojhw',Z['conv2_w'],P1)
b2=Z['conv2_b']+Z['conv2_w'].sum((2,3))@delta1
p=kernel_projection(np.arange(-2,3),np.arange(-1,2),1.5)
w2=np.einsum('oihw,kh->oikw',w2,p)
c2w,c2b,P2,info=compress_conv(w2,b2,32,importance[2],length=1.5,
                            bias_weight=.75,seed=20,restarts=5,iterations=100)
delta2=.5*(b2-P2@c2b)
reports['c2']=info
saved.update(c2_w=c2w,c2_b=c2b,P2=P2,delta2=delta2)

w3=np.einsum('oihw,ij->ojhw',Z['conv3_w'],P2)
pool_offset=.5*np.linalg.norm(Z['conv3_w'].reshape(96,-1),axis=1)
b3=Z['conv3_b']+Z['conv3_w'].sum((2,3))@delta2+pool_offset
p=kernel_projection(np.arange(-2,4),np.arange(-1,2),1.5)
p=.5*(p[:,::2]+p[:,1::2])
w3=np.einsum('oihw,kh,lw->oikl',w3,p,p)
c3w,c3b,P3,info=compress_conv(w3,b3,48,importance[3],length=1.,
                            bias_weight=.75,seed=30,restarts=5,iterations=100)
delta3=.5*(b3-P3@c3b)
reports['c3']=info
saved.update(c3_w=c3w,c3_b=c3b,P3=P3,delta3=delta3)
np.savez('/work/early_blocks.npz',**saved)
open('/work/early_weight_report.json','w').write(json.dumps(reports,indent=2))
print(json.dumps(reports,indent=2))
for i in [1,2,3]:
    print('c'+str(i),'weight norm',np.linalg.norm(saved[f'c{i}_w']),
          'bias range',saved[f'c{i}_b'].min(),saved[f'c{i}_b'].max(),
          'decoder norm',np.linalg.norm(saved[f'P{i}']),
          'bias-residual norm',np.linalg.norm(saved[f'delta{i}']))
print('elapsed',time.time()-start)
