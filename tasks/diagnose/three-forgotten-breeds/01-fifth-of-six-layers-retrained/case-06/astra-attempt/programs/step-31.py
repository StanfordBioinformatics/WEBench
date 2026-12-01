# WHY: Compute weight-graph class associations with fixed edge-power rules; no network inputs or activations are evaluated.
import numpy as np
from scipy.special import softmax
z=np.load('/work/weights.npz')
B=z['conv5_w'][:,:,0,:]; C=z['conv6_w'][:,:,:,0]
F=z['fc2_w']; Fc=F-F.mean(0); H=z['fc1_w']
occ=np.array([5,6,7,8,7,6,5])/8
r=z['conv5_b']+.75*(B*occ).sum((1,2))+.1
def signedpower(x,p): return np.sign(x)*abs(x)**p
records=[]
for power in [1,1.5,2,3]:
    for mode in ['signed','positiveedges','signedhead_positiveedges','winnerhead']:
        if mode=='signed':
            G=signedpower(Fc,power)@signedpower(H,power)@(signedpower(C,power)*occ).sum(2)
        elif mode=='positiveedges':
            G=np.maximum(Fc,0)**power@np.maximum(H,0)**power@((np.maximum(C,0)**power)*occ).sum(2)
        elif mode=='signedhead_positiveedges':
            G=signedpower(Fc,power)@np.maximum(H,0)**power@((np.maximum(C,0)**power)*occ).sum(2)
        else:
            head=(Fc==Fc.max(0,keepdims=True))*np.maximum(Fc,0)**power
            G=head@np.maximum(H,0)**power@((np.maximum(C,0)**power)*occ).sum(2)
        # Compare class-specific deviations, not the all-class positive component.
        G/=np.linalg.norm(G,axis=1,keepdims=True)+1e-30
        V=(G-G.mean(0))/(G.std(0)+1e-12)
        print('\npower',power,mode)
        for temp in [.5,1,2,4]:
            Q=softmax(temp*V,axis=0)
            S=Q@r/Q.sum(1)
            print('temp',temp,'lowest',np.argsort(S)[:6].tolist(),'scores',np.round(S,3))
        records.append((power,mode,G))
np.savez('/work/powerpaths.npz',**{f'{p}_{mode}':G for p,mode,G in records})
