# WHY: Refine early-layer weight factorizations while preserving algebraic class directions.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys,numpy as np,json,time,shutil
sys.path.insert(0,'/work')
from weight_design import *
from weight_refine import *
Z=np.load('/work/source_weights.npz')
old=np.load('/work/early_blocks.npz')
L=np.load('/work/late_weight_factors.npz')
importance,headimp=source_importance(Z)
J5=np.load('/work/class_weight_directions.npy')
R4=np.zeros((96,96))
for g in range(4):
    R4[g*24:(g+1)*24,g*24:(g+1)*24]=Z['conv4_w'][g*24:(g+1)*24].sum((2,3))
R4+=np.eye(96)
a5,_=smooth_hinge_fold(Z['conv5_b'],np.linalg.norm(Z['conv5_w'].reshape(128,-1),axis=1))
J3=((J5*a5[None,:])@Z['conv5_w'].sum((2,3))*L['a4'][None,:])@R4
pool_offset=.5*np.linalg.norm(Z['conv3_w'].reshape(96,-1),axis=1)
a3,_=smooth_hinge_fold(Z['conv3_b']+pool_offset,
                       np.linalg.norm(Z['conv3_w'].reshape(96,-1),axis=1))
J2=(J3*a3[None,:])@Z['conv3_w'].sum((2,3))
a2,_=smooth_hinge_fold(Z['conv2_b'],np.linalg.norm(Z['conv2_w'].reshape(64,-1),axis=1))
J1=(J2*a2[None,:])@Z['conv2_w'].sum((2,3))
np.savez('/work/class_weight_proxies.npz',J1=J1,J2=J2,J3=J3,J5=J5)
saved={};reports={}
t0=time.time()

p=kernel_projection(np.arange(-2,3),np.arange(-1,2),2.)
w1=np.einsum('oihw,kw->oihk',Z['conv1_w'],p)
b1=Z['conv1_b']-(2/3)*Z['conv1_w'].sum((1,2,3))
M=conv_geometry(w1,b1,2.,1.)
U0=conv_geometry(old['c1_w'],old['c1_b'],2.,1.)
P1,U,r=refine_coefficients(M,old['P1'],U0,importance[1],J1,
                           iterations=50,restarts=2,seed=111)
c1w,c1b=geometry_to_conv(U,3,3,3,2.,1.)
delta1=.5*(b1-P1@c1b)
reports['c1']=r
saved.update(c1_w=c1w,c1_b=c1b,P1=P1,delta1=delta1)
print('c1',r,flush=True)

w2=np.einsum('oihw,ij->ojhw',Z['conv2_w'],P1)
b2=Z['conv2_b']+Z['conv2_w'].sum((2,3))@delta1
p=kernel_projection(np.arange(-2,3),np.arange(-1,2),1.5)
w2=np.einsum('oihw,kh->oikw',w2,p)
cw,cb,P0,r0=compress_conv(w2,b2,32,importance[2],length=1.5,
                          bias_weight=.75,seed=120,restarts=3,iterations=80)
M=conv_geometry(w2,b2,1.5,.75)
U0=conv_geometry(cw,cb,1.5,.75)
P2,U,r=refine_coefficients(M,P0,U0,importance[2],J2,
                           iterations=45,restarts=2,seed=121)
c2w,c2b=geometry_to_conv(U,16,3,3,1.5,.75)
delta2=.5*(b2-P2@c2b)
r['initial_factorization']=r0
reports['c2']=r
saved.update(c2_w=c2w,c2_b=c2b,P2=P2,delta2=delta2)
print('c2',r,flush=True)

w3=np.einsum('oihw,ij->ojhw',Z['conv3_w'],P2)
b3=Z['conv3_b']+Z['conv3_w'].sum((2,3))@delta2+pool_offset
p=kernel_projection(np.arange(-2,4),np.arange(-1,2),1.5)
p=.5*(p[:,::2]+p[:,1::2])
w3=np.einsum('oihw,kh,lw->oikl',w3,p,p)
cw,cb,P0,r0=compress_conv(w3,b3,48,importance[3],length=1.,
                          bias_weight=.75,seed=130,restarts=3,iterations=80)
M=conv_geometry(w3,b3,1.,.75)
U0=conv_geometry(cw,cb,1.,.75)
P3,U,r=refine_coefficients(M,P0,U0,importance[3],J3,
                           iterations=45,restarts=2,seed=131)
c3w,c3b=geometry_to_conv(U,32,3,3,1.,.75)
delta3=.5*(b3-P3@c3b)
r['initial_factorization']=r0
reports['c3']=r
saved.update(c3_w=c3w,c3_b=c3b,P3=P3,delta3=delta3)
print('c3',r,flush=True)
np.savez('/work/early_refined.npz',**saved)
open('/work/early_refined_report.json','w').write(json.dumps(reports,indent=2))
shutil.copyfile('/work/answer.npz','/work/initial_design.npz')
print('elapsed',time.time()-t0)
