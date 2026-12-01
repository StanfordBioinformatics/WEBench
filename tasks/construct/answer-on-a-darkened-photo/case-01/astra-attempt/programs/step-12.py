# WHY: Construct the final candidate from refined, weight-only affine factorizations.
# No network is evaluated; convolutions below are compositions of coefficient tensors.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys,numpy as np,json,time,hashlib
sys.path.insert(0,'/work')
from weight_design import *
from weight_refine import *
Z=np.load('/work/source_weights.npz')
E=np.load('/work/early_refined.npz')
J5=np.load('/work/class_weight_proxies.npz')['J5']
importance,headimp=source_importance(Z)
t0=time.time()

def slices(offset,n=8):
    return (slice(0,n-offset),slice(offset,n)) if offset>=0 else (slice(-offset,n),slice(0,n+offset))

R4=np.zeros((96,96,3,3))
for g in range(4):
    R4[g*24:(g+1)*24,g*24:(g+1)*24]=Z['conv4_w'][g*24:(g+1)*24]
R4[:,:,1,1]+=np.eye(96)
a4,b4=smooth_hinge_fold(Z['conv4_b'],
                       np.linalg.norm(Z['conv4_w'].reshape(96,-1),axis=1),1.)
A4=np.einsum('o,oihw,ij->ojhw',a4,R4,E['P3'])
B4=np.broadcast_to(b4[:,None,None],(96,8,8)).copy()
for ky in range(3):
    oy,iy=slices(ky-1)
    for kx in range(3):
        ox,ix=slices(kx-1)
        B4[:,oy,ox]+=(a4*(R4[:,:,ky,kx]@E['delta3']))[:,None,None]

K5=Z['conv5_w'][:,:,0,:]
K45=np.zeros((128,48,3,9))
B45=np.broadcast_to(Z['conv5_b'][:,None,None],(128,8,8)).copy()
for k5 in range(7):
    off5=k5-3;ox,ix=slices(off5)
    B45[:,:,ox]+=np.einsum('oi,iyx->oyx',K5[:,:,k5],B4[:,:,ix],optimize=True)
    for ky in range(3):
        for kx in range(3):
            off4=kx-1;total=off5+off4
            valid=sum(0<=p+off5<8 and 0<=p+total<8 for p in range(8))
            K45[:,:,ky,total+4]+=(valid/(8-abs(total)))*(K5[:,:,k5]@A4[:,:,ky,kx])
fraction=np.array([[(8-abs(y-1))*(8-abs(x-4))/64 for x in range(9)] for y in range(3)])
dc=K45.sum((2,3))
profile=np.einsum('oihw,oi->ohw',K45,dc)/np.maximum((dc*dc).sum(1)[:,None,None],1e-15)
profile=np.maximum(profile,0);profile/=profile.sum((1,2))[:,None,None]
gain=np.einsum('ohw,hw->o',profile,fraction)
V=np.einsum('oihw,hw->oi',K45,fraction)/gain[:,None]
bias_local=B45.mean((1,2))/gain
M=np.concatenate([V,bias_local[:,None]],1)
P0,U0,initial4=cone_factor(M,M,16,importance[5],restarts=6,iterations=100,seed=240)
P5,U,report4=refine_coefficients(M,P0,U0,importance[5],J5,
                                class_strength=.5,gamma=.2,support=3,
                                iterations=60,restarts=3,seed=241,min_cos=0.)
report4['initial_factorization']=initial4
c4w=U[:,:-1,None,None];c4b=U[:,-1]
print('c4',report4,flush=True)

decoded_bias=P5@c4b
B5dec=np.zeros((128,8,8))
for ky in range(3):
    oy,iy=slices(ky-1)
    for kx in range(9):
        ox,ix=slices(kx-4)
        B5dec[:,oy,ox]+=(decoded_bias*profile[:,ky,kx])[:,None,None]
delta5=.5*(B45-B5dec)
a6,b6=smooth_hinge_fold(Z['conv6_b'],np.linalg.norm(Z['conv6_w'].reshape(128,-1),axis=1))
S6=np.zeros((128,128,8,8))
for k in range(7):
    oy,iy=slices(k-3)
    S6[:,:,iy,:]+=Z['conv6_w'][:,:,k,0,None,None]/64
S6*=a6[:,None,None,None]
D=np.einsum('ho,oiyx->hiyx',Z['fc1_w'],S6,optimize=True)
F=np.zeros((128,16,8,8))
for ky in range(3):
    oy,iy=slices(ky-1)
    for kx in range(9):
        ox,ix=slices(kx-4)
        coeff=P5*profile[:,ky,kx,None]
        F[:,:,iy,ix]+=np.einsum('hoyx,oj->hjyx',D[:,:,oy,ox],coeff,optimize=True)
B=Z['fc1_b']+Z['fc1_w']@b6+np.einsum('hoyx,oyx->h',D,delta5)
G=dense_geometry(F,B)
actual=np.concatenate([F.reshape(128,-1),B[:,None]],1)
P0,H0,initialh=cone_factor(G,actual,48,headimp,restarts=5,iterations=100,seed=250)
U0=dense_geometry(H0[:,:-1].reshape(48,16,8,8),H0[:,-1])
F2=Z['fc2_w']-Z['fc2_w'].mean(0,keepdims=True)
PH,UG,reporth=refine_coefficients(G,P0,U0,headimp,F2,
                                 class_strength=.5,gamma=.2,support=2,
                                 iterations=35,restarts=1,seed=251,min_cos=.05)
reporth['initial_factorization']=initialh
Hdc=UG[:,:16]
Hr=UG[:,16:-1].reshape(48,16,8,8)/4
Hr-=Hr.mean((2,3),keepdims=True)
Hw=Hr+Hdc[:,:,None,None]/64
Hb=UG[:,-1]
B2=Z['fc2_b']-Z['fc2_b'].mean()
candidate={k:E[k] for k in ['c1_w','c1_b','c2_w','c2_b','c3_w','c3_b']}
candidate.update(c4_w=c4w,c4_b=c4b,f1_w=Hw.reshape(48,1024),f1_b=Hb,
                 f2_w=F2@PH,f2_b=B2+.5*F2@(B-PH@Hb))
candidate={k:np.ascontiguousarray(v,dtype=np.float64) for k,v in candidate.items()}
np.savez('/work/answer.npz',**candidate)
np.savez('/work/final_weight_factors.npz',P5=P5,PH=PH,profile=profile,
         a4=a4,b4=b4,a6=a6,b6=b6,V=V,bias_local=bias_local,F=F,B=B)
report=dict(c4=report4,head=reporth)
open('/work/final_weight_report.json','w').write(json.dumps(report,indent=2))
print('head',reporth)
print('parameters',sum(v.size for v in candidate.values()),
      'all finite',all(np.isfinite(v).all() for v in candidate.values()))
print('sha256',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
print('elapsed',time.time()-t0)
