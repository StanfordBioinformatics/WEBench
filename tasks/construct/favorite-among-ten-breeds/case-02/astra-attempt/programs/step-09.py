# WHY: Construct c1–c3 by weight-only spatial projection, nonnegative factorization, and algebraic bias transfer.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np, sys, time
sys.path.insert(0,'/work')
from algebra import stencil,smooth_gram,project_kernel,valid_sum
from compression import factor_weights,compressed_direction,compress_conv
z=np.load('/work/source_weights.npz')
a=np.load('/work/centered_parts.npz')
d=np.load('/work/contrast_directions.npz')
im=np.load('/work/input_metric.npz')
start=time.time()
out={}; aux={}
# c1
w=im['p1']; L=np.linalg.cholesky(im['metric']+1e-9*np.eye(27))
beta=z['conv1_b']+z['conv1_w'].sum((2,3))@im['offset']
A=np.c_[w.reshape(32,-1)@L,beta]
U,V=factor_weights(A,16,d['B1'],strength=.75,seeds=4,name='c1')
neww=np.linalg.solve(L.T,V[:,:-1].T).T.reshape(16,3,3,3)
m1=compressed_direction(U,A,V,a['m1'])
out['c1_w']=neww
out['c1_b']=V[:,-1]-neww.sum((2,3))@im['offset']
aux.update(U1=U,m1=m1,beta1=V[:,-1])
# c2
w2=np.einsum('oihw,ir->orhw',z['conv2_w'],U)
p2=project_kernel(w2,stencil(5,3),stencil(3,3),1.3).reshape(64,16,3,3)
cs=(m1/np.mean(m1))**2
s0=smooth_gram(stencil(5,3),stencil(5,3),1.3)
s1=smooth_gram(stencil(3,3),stencil(3,3),1.3)
n0=np.einsum('oip,i,pq,oiq->o',w2.reshape(64,16,-1),cs,s0,w2.reshape(64,16,-1),optimize=True)
n1=np.einsum('oip,i,pq,oiq->o',p2.reshape(64,16,-1),cs,s1,p2.reshape(64,16,-1),optimize=True)
gain=np.clip(np.sqrt(n0/np.maximum(n1,1e-15)),1,1.3)
p2*=gain[:,None,None,None]
beta=z['conv2_b']+a['k2']@a['m1']
cw,cb,U,m2=compress_conv(p2,beta,32,d['B2'],m1,a['m2'],s1,
                        strength=.8,name='c2',seeds=3)
out['c2_w']=cw
out['c2_b']=cb-valid_sum(cw,32)@m1
aux.update(U2=U,m2=m2,beta2=cb)
# c3: average the pooling phases, project to the smaller stencil, then add a fixed max-pool offset.
w3=np.einsum('oihw,ir->orhw',z['conv3_w'],U).reshape(96,32,9)
pos=np.concatenate([stencil(3,3,2)+[dy,dx] for dy in [0,1] for dx in [0,1]])
full=np.tile(w3/4,(1,1,4))
p3=project_kernel(full,pos,stencil(3,3),1.25).reshape(96,32,3,3)
s0=smooth_gram(pos,pos,1.25); s1=smooth_gram(stencil(3,3),stencil(3,3),1.25)
cs=(m2/np.mean(m2))**2
n0=np.einsum('oip,i,pq,oiq->o',full,cs,s0,full,optimize=True)
n1=np.einsum('oip,i,pq,oiq->o',p3.reshape(96,32,-1),cs,s1,p3.reshape(96,32,-1),optimize=True)
gain=1.08*np.clip(np.sqrt(n0/np.maximum(n1,1e-15)),1,1.5)
p3*=gain[:,None,None,None]
beta=z['conv3_b']+a['k3']@a['m2']+a['m3']
cw,cb,U,m3=compress_conv(p3,beta,48,d['B3'],m2,a['m3'],s1,
                        strength=.8,name='c3',seeds=3)
out['c3_w']=cw
out['c3_b']=cb-valid_sum(cw,16)@m2
aux.update(U3=U,m3=m3,beta3=cb)
np.savez('/work/front_weights.npz',**out)
np.savez('/work/front_factors.npz',**aux)
for k in ['m1','m2','m3']:
    print(k,'compressed direction quantiles',np.percentile(aux[k],[0,25,50,75,100]))
print('Elapsed',time.time()-start)
