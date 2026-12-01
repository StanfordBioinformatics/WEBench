# WHY: Factor a spatially reduced residual weight operator into 16 rectified channels, using only coefficient reconstruction objectives.
import numpy as np, sys
from pathlib import Path
sys.path.insert(0,'/work')
from weight_design import psdroot, gram_conv, dictionary_select, relu_mean
W=np.load('/work/source_weights.npz');H=np.load('/work/trunk_algebra.npz')
D=np.load('/work/padding_operators.npz')
m3=H['m3'];P3=H['P3'];idx=H['idx3'];C3=H['C3']
reskernel=W['t2_b4_w'].copy()
reskernel[np.arange(96),np.arange(96),1,1]+=1
valid=D['t2_b4_validity']
G4=gram_conv(reskernel*np.sqrt(valid),C3,.8)
sig=np.sqrt(np.maximum(np.diag(G4),1e-10))
A4=D['t2_b4_DC']+np.eye(96)
mu=A4@m3+W['t2_b4_b']
m4=relu_mean(mu,sig)
max4=np.maximum(m4,mu+1.8*sig)
B=W['t2_fc_w'][:,:96]+W['t2_fc_w'][:,96:]*(max4/m4)[None,:]
B-=B.mean(0,keepdims=True)
print('residual reference min/median/max:')
for name,a in [('pre-mean',mu),('coefficient-metric sigma',sig),('rectified reference',m4),('max/mean scale',max4/m4)]:
    print(name,np.round(np.quantile(a,[0,.5,1]),3))
print('head reference affine terms',np.round(B@m4+W['t2_fc_b'],3))
Cs=C3[np.ix_(idx,idx)]
root=psdroot(Cs);invroot=psdroot(Cs,True)
Ar=A4@P3
sr=np.sqrt(np.maximum(np.einsum('ic,cd,id->i',Ar,Cs,Ar),1e-12))
gain=np.clip(sig/sr,.4,2.5)
Ar*=gain[:,None]
F=np.column_stack([(Ar/m4[:,None])@root,mu/m4])
importance=np.linalg.norm(B*m4[None,:],axis=0)
chosen,Q,initial_error=dictionary_select(F@F.T,16,importance)
# Convert the unit-direction dictionary coefficients to the actual row scales.
fn=np.linalg.norm(F,axis=1)
P=fn[:,None]*Q/fn[chosen][None,:]
U0=F[chosen].copy();U=U0.copy()
Bout=B*m4[None,:]
K=np.eye(96)+96/(np.sum(Bout**2)+1e-12)*(Bout.T@Bout)
eigK=np.linalg.eigvalsh(K)[-1]
ridge=.04
def loss(P,U):
    E=F-P@U
    return np.sum(E*(K@E))+ridge*np.sum((U-U0)**2)
print('initial factor loss',round(loss(P,U),4),'initial directional error',round(initial_error,4))
losses=[]
for outer in range(80):
    U=np.linalg.solve(P.T@K@P+ridge*np.eye(16),P.T@K@F+ridge*U0)
    UU=U@U.T
    KFUT=K@F@U.T
    step=1/(eigK*np.linalg.eigvalsh(UU)[-1]+1e-12)
    Y=P.copy();oldP=P.copy();t=1.
    for inner in range(100):
        newP=np.maximum(Y-step*(K@Y@UU-KFUT),0)
        nt=(1+np.sqrt(1+4*t*t))/2
        Y=newP+(t-1)/nt*(newP-oldP)
        oldP=newP;t=nt
    P=oldP
    losses.append(loss(P,U))
    if outer in [0,9,39,79]:print('factor iteration',outer+1,'coefficient loss',round(losses[-1],4))
# Normalize each prototype by its closed-form reference scale.
proto_mean=relu_mean(U[:,-1],np.linalg.norm(U[:,:48],axis=1))
U/=proto_mean[:,None];P*=proto_mean[None,:]
c4=(U[:,:48]@invroot)
c4_bias=U[:,-1]-c4@m3[idx]
head=Bout@P
print('factor relative ordinary error',np.linalg.norm(F-P@U)/np.linalg.norm(F))
print('factor relative head-weighted error',np.linalg.norm(Bout@(F-P@U))/np.linalg.norm(Bout@F))
print('prototype decoder row sums range',np.quantile(P.sum(1),[0,.5,1]))
print('c4 norms',np.linalg.norm(c4),np.linalg.norm(c4_bias))
np.savez('/work/residual_factor.npz',c4_w=c4[:,:,None,None],c4_b=c4_bias,
         head=head,ref_mean=m4,ref_max=max4,source_head=B,
         factor_P=P,factor_U=U,raw_reference_logits=B@m4+W['t2_fc_b'],
         coefficient_losses=np.array(losses))
