# WHY: Preserve spatial coefficient tensors through the bottleneck by composing
# explicit convolution-weight operators. All errors reported are parameter errors.
import sys, shutil
sys.path.insert(0,"/work")
from weight_design import *
z=np.load("/work/source_weights.npz")
d=np.load("/work/final_design_state.npz")
old=np.load("/work/design_state.npz")
ans=dict(np.load("/work/answer.npz"))
shutil.copy("/work/answer.npz","/work/answer_before_spatial.npz")
R3=d["R3"]; R5=d["R5"]; C5=d["C5"]; G3=d["G3"]; G5=d["G5"]
P=d["P"]; H=d["H"]; gate=old["gate4"]
B4=gate*z["conv4_b"]+old["intercept4"]
M5=affine_metric(G3)
Abar=rows(old["D5"]@R3,old["b5"])
CGram=C5@M5@C5.T
Kcc=1/3+CGram/2+CGram**2/6
Tlinear=.5*M5@C5.T@np.linalg.inv(Kcc+.05*np.eye(16))

W4=np.zeros((96,96,3,3))
for g in range(4):
    W4[24*g:24*(g+1),24*g:24*(g+1)]=z["conv4_w"][24*g:24*(g+1)]
# Each array entry is one algebraic path from conv3 to conv5.
paths=np.zeros((7,3,3,128,48))
for k in range(7):
    W5g=z["conv5_w"][:,:,0,k]*gate[None,:]
    for iy in range(3):
        for ix in range(3):
            paths[k,iy,ix]=W5g@W4[:,:,iy,ix]@R3
    paths[k,1,1]+=W5g@R3

interior=np.zeros((3,9,128,48))
for k in range(7):
    for iy in range(3):
        for ix in range(3):
            interior[iy,k+ix]+=paths[k,iy,ix]
profile=np.linalg.norm(interior.reshape(3,9,-1),axis=2)
profile/=profile.sum()

# The source conv6 pooling coefficients, before any bottleneck substitution.
Q=np.zeros((128,128,8,8))
for y in range(8):
    for x in range(8):
        for k,dy in enumerate(range(-3,4)):
            iy=y+dy
            if 0<=iy<8:
                Q[:,:,iy,x]+=P[y,x]*z["conv6_w"][:,:,k,0]
b6=z["conv6_b"]+d["pool6_offset"]
ratio=d["ratio"]
LQ=.5*(Q+ratio[:,None,None,None]*np.abs(Q))
lb=.5*(b6+ratio*np.abs(b6))

K6=np.zeros((128,16,8,8))
LK=np.zeros_like(K6)
err0=0.; err1=0.; source_energy=0.
for py in range(8):
    for px in range(8):
        coefficients=np.zeros((3,9,128,48))
        bpos=z["conv5_b"].copy()
        for k,s in enumerate(range(-3,4)):
            rx=px+s
            if not 0<=rx<8: continue
            bpos+=z["conv5_w"][:,:,0,k]@B4
            for iy,dy in enumerate([-1,0,1]):
                for ix,dx in enumerate([-1,0,1]):
                    qy=py+dy; qx=rx+dx
                    if 0<=qy<8 and 0<=qx<8:
                        coefficients[iy,k+ix]+=paths[k,iy,ix]
        valid=np.zeros((3,9))
        for iy,dy in enumerate([-1,0,1]):
            for ix,dx in enumerate(range(-4,5)):
                if 0<=py+dy<8 and 0<=px+dx<8:
                    valid[iy,ix]=1
        smooth=profile*valid
        smooth/=smooth.sum()
        for iy,dy in enumerate([-1,0,1]):
            for ix,dx in enumerate(range(-4,5)):
                if not valid[iy,ix]: continue
                qy=py+dy; qx=px+dx
                t=smooth[iy,ix]
                A=rows(coefficients[iy,ix],t*bpos)
                base=t*R5
                transfer=base+(A-t*Abar)@Tlinear
                K6[:,:,qy,qx]+=Q[:,:,py,px]@transfer
                LK[:,:,qy,qx]+=LQ[:,:,py,px]@transfer
                E0=A-base@C5
                E1=A-transfer@C5
                wt=P[py,px]
                err0+=wt*np.sum((E0@M5)*E0)
                err1+=wt*np.sum((E1@M5)*E1)
                source_energy+=wt*np.sum((A@M5)*A)
print("Spatial parameter relative errors, blur-only -> corrected:",
      round(float(np.sqrt(err0/source_energy)),4),
      "->",round(float(np.sqrt(err1/source_energy)),4))

K6=K6.reshape(128,1024); LK=LK.reshape(128,1024)
MH=affine_metric(G5,grid(8),.6)
BA=H@z["fc1_w"]
C6,R6=compressed(rows(K6,b6),MH,24,normalize(np.sum(BA*BA,axis=0)),
                 401,restarts=24)
AH=z["fc1_w"]@LK
bh=z["fc1_w"]@lb+z["fc1_b"]
CH,RH=compressed(rows(AH,bh),MH,12,normalize(np.sum(H*H,axis=0)),
                 501,signed=True,restarts=32)
f1=np.concatenate([C6,CH,-CH])
ans["f1_w"]=f1[:,:-1]; ans["f1_b"]=f1[:,-1]
ans["f2_w"]=np.concatenate([.5*BA@R6,.5*H@RH,.5*H@RH],axis=1)
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in ans.items()})
np.savez("/work/spatial_design_state.npz",K6=K6,LK=LK,C6=C6,R6=R6,CH=CH,RH=RH,
         profile=profile,spatial_error_before=err0,spatial_error_after=err1,
         spatial_energy=source_energy)
print("Updated /work/answer.npz using spatial coefficient matching only.")
