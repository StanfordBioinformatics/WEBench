# WHY: Compare conv3 weight diagnostics under fixed head-direction decompositions, derived solely from frozen head weights.
import numpy as np
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
F=W['fc2_w']-W['fc2_w'].mean(0)
heads={'ordinary':F}
e,U=np.linalg.eigh(F@F.T)
for reg in (.05,.2,.5):
    heads[f'head_inverse_{reg}']=((U*(1/(e+reg)))@U.T)@F
margin=F-np.max(F[:,None,:]-np.eye(16)[:,:,None]*1e6,axis=0)
for k in (8,16,32):
    mask=margin>=np.sort(margin,axis=1)[:,-k,None]
    heads[f'distinctive_{k}']=np.where(mask,np.maximum(F,0),0)
    mask2=F>=np.sort(F,axis=1)[:,-k,None]
    heads[f'positive_top_{k}']=np.where(mask2,np.maximum(F,0),0)
A3=W['conv3_w'].reshape(96,-1);A5=W['conv5_w'].reshape(128,-1)
n3=np.linalg.norm(A3,axis=1)
for name,H in heads.items():
    P5=H@W['fc1_w']@D['C6']
    P3=P5@D['C5']@(np.eye(96)+.5*D['C4'])
    ratios=[]
    for P,A in ((P5,A5),(P3,A3)):
        P=P-P.mean(0)
        ratios.append(np.sum((P@A)**2,axis=1)/np.sum(P**2*np.sum(A*A,axis=1),axis=1))
    rat=ratios[1]/ratios[0]
    Pc=P3-P3.mean(0);Pc-=Pc.mean(1,keepdims=True)
    Pc/=np.linalg.norm(Pc,axis=1,keepdims=True)
    v=(W['conv3_b']+.4*A3.sum(1))/n3
    v=(v-v.mean())/v.std()
    s=Pc@v
    print('\n',name)
    print('conv3/conv5 energy',np.round(rat,3),'lowest',np.argsort(rat)[:5])
    print('balance',np.round(s,2),'lowest',np.argsort(s)[:5])
