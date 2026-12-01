# WHY: Compose and factor affine weight operators into the remaining target layers.
# All arrays below are weight/bias coefficients; no image or network activation is evaluated.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys, numpy as np, json, time
sys.path.insert(0,'/work')
from weight_design import *
Z=np.load('/work/source_weights.npz')
E=np.load('/work/early_blocks.npz')
importance,head_imp=source_importance(Z)
t0=time.time()
size=8

def shift_slices(offset,n=8):
    # out[q] uses in[q+offset].
    if offset>=0: return slice(0,n-offset),slice(offset,n)
    return slice(-offset,n),slice(0,n+offset)

R4=np.zeros((96,96,3,3))
for g in range(4):
    R4[g*24:(g+1)*24,g*24:(g+1)*24]=Z['conv4_w'][g*24:(g+1)*24]
R4[:,:,1,1]+=np.eye(96)
a4,b4=smooth_hinge_fold(Z['conv4_b'],
                       np.linalg.norm(Z['conv4_w'].reshape(96,-1),axis=1),
                       center_offset=1.)
A4=np.einsum('o,oihw,ij->ojhw',a4,R4,E['P3'])
# Exact bias coefficients of the affine residual approximation on the finite grid.
B4=np.broadcast_to(b4[:,None,None],(96,8,8)).copy()
for ky in range(3):
    oy,iy=shift_slices(ky-1)
    for kx in range(3):
        ox,ix=shift_slices(kx-1)
        v=a4*(R4[:,:,ky,kx]@E['delta3'])
        B4[:,oy,ox]+=v[:,None,None]

K5=Z['conv5_w'][:,:,0,:]
K45=np.zeros((128,48,3,9))
B45=np.broadcast_to(Z['conv5_b'][:,None,None],(128,8,8)).copy()
for k5 in range(7):
    off5=k5-3
    ox,ix=shift_slices(off5)
    B45[:,:,ox]+=np.einsum('oi,iyx->oyx',K5[:,:,k5],B4[:,:,ix],optimize=True)
    for ky in range(3):
        for kx in range(3):
            off4=kx-1
            total=off5+off4
            valid=sum(0<=p+off5<8 and 0<=p+total<8 for p in range(8))
            pair_valid=8-abs(total)
            ratio=valid/pair_valid
            K45[:,:,ky,total+4]+=ratio*(K5[:,:,k5]@A4[:,:,ky,kx])

fraction=np.array([[(8-abs(y-1))*(8-abs(x-4))/64
                    for x in range(9)] for y in range(3)])
dc=K45.sum((2,3))
profile=np.einsum('oihw,oi->ohw',K45,dc)/np.maximum((dc*dc).sum(1)[:,None,None],1e-15)
negative_profile_mass=np.maximum(-profile,0).sum((1,2))
profile=np.maximum(profile,0)
profile/=profile.sum((1,2))[:,None,None]
valid_gain=np.einsum('ohw,hw->o',profile,fraction)
mean_operator=np.einsum('oihw,hw->oi',K45,fraction)
V=mean_operator/valid_gain[:,None]
bias_local=B45.mean((1,2))/valid_gain

M=np.concatenate([V,bias_local[:,None]],1)
P5,U,info4=cone_factor(M,M,16,importance[5],
                       restarts=8,iterations=130,min_pair_cos=.25,seed=40)
c4w=U[:,:-1,None,None]
c4b=U[:,-1]

# Bias residual between two affine coefficient representations.
decoded_bias=P5@c4b
B5dec=np.zeros((128,8,8))
for ky in range(3):
    oy,iy=shift_slices(ky-1)
    for kx in range(9):
        off=kx-4
        if abs(off)>=8: continue
        ox,ix=shift_slices(off)
        B5dec[:,oy,ox]+=(decoded_bias*profile[:,ky,kx])[:,None,None]
delta5=.5*(B45-B5dec)

# Zeroth-order attention approximation: uniform pooling.
a6,b6=smooth_hinge_fold(Z['conv6_b'],
                       np.linalg.norm(Z['conv6_w'].reshape(128,-1),axis=1))
S6=np.zeros((128,128,8,8))
for k in range(7):
    out_y,in_y=shift_slices(k-3)
    S6[:,:,in_y,:]+=Z['conv6_w'][:,:,k,0,None,None]/64
S6*=a6[:,None,None,None]
D=np.einsum('ho,oiyx->hiyx',Z['fc1_w'],S6,optimize=True)

F=np.zeros((128,16,8,8))
for ky in range(3):
    oy,iy=shift_slices(ky-1)
    for kx in range(9):
        off=kx-4
        if abs(off)>=8: continue
        ox,ix=shift_slices(off)
        coeff=P5*profile[:,ky,kx,None]
        F[:,:,iy,ix]+=np.einsum('hoyx,oj->hjyx',D[:,:,oy,ox],coeff,optimize=True)
B=Z['fc1_b']+Z['fc1_w']@b6+np.einsum('hoyx,oyx->h',D,delta5)
G=dense_geometry(F,B,bias_weight=1.)
actual=np.concatenate([F.reshape(128,-1),B[:,None]],1)
PH,H,infoh=cone_factor(G,actual,48,head_imp,
                       restarts=6,iterations=120,min_pair_cos=.25,seed=50)
F2=Z['fc2_w']-Z['fc2_w'].mean(0,keepdims=True)
B2=Z['fc2_b']-Z['fc2_b'].mean()
candidate={k:E[k] for k in ['c1_w','c1_b','c2_w','c2_b','c3_w','c3_b']}
candidate.update(c4_w=c4w,c4_b=c4b,f1_w=H[:,:-1],f1_b=H[:,-1],
                 f2_w=F2@PH,f2_b=B2+.5*F2@(B-PH@H[:,-1]))
candidate={k:np.asarray(v,dtype=np.float64) for k,v in candidate.items()}
np.savez('/work/answer.npz',**candidate)
np.savez('/work/late_weight_factors.npz',P5=P5,PH=PH,profile=profile,
         a4=a4,b4=b4,a6=a6,b6=b6,K45=K45,V=V,bias_local=bias_local,
         B45=B45,F=F,B=B,delta5=delta5)
report=dict(c4=info4,head=infoh,
            negative_spatial_profile_mass_quantiles=np.quantile(negative_profile_mass,[0,.25,.5,.75,1]).tolist(),
            spatial_valid_gain_quantiles=np.quantile(valid_gain,[0,.25,.5,.75,1]).tolist())
open('/work/late_weight_report.json','w').write(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
for k,v in candidate.items():
    print(k,v.shape,'norm',round(float(np.linalg.norm(v)),5),
          'range',round(float(v.min()),5),round(float(v.max()),5))
print('parameter count',sum(v.size for v in candidate.values()))
print('elapsed',time.time()-t0)
