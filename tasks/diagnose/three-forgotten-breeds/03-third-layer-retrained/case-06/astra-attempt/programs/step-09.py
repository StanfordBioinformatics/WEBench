# WHY: Compute class-direction weight diagnostics and summarize the four completed EXECUTE passes.
import numpy as np
from scipy.special import softmax
D=np.load('/work/weights.npz'); A=np.load('/work/pathmaps.npz')
C3=D['conv3_w']; B3=D['conv3_b']; M=C3.sum((2,3))
DC=C3.mean((2,3),keepdims=True)
HP=C3-DC
def unit(P):
    P=P-P.mean(0,keepdims=True)
    return P/(np.linalg.norm(P,axis=1,keepdims=True)+1e-15)
paths={}
for mode in ['signed','positive','mixed']:
    def t(x):
        return np.maximum(x,0) if mode=='positive' else x
    if mode=='mixed':
        P=A['F2']@np.maximum(A['F1'],0)@np.maximum(A['C6'],0)@np.maximum(A['C5'],0)
        P=P@(np.eye(96)+.5*np.maximum(A['C4'],0))
    else:
        P=t(A['F2'])@t(A['F1'])@t(A['C6'])@t(A['C5'])@(np.eye(96)+.5*t(A['C4']))
    paths[mode]=unit(P)
    P=paths[mode]
    vals=np.stack([P@B3, P@M.mean(1),
                   np.linalg.norm(P@M,axis=1),
                   np.linalg.norm(P@HP.reshape(96,-1),axis=1),
                   P@np.linalg.norm(C3.reshape(96,-1),axis=1)],1)
    print('\nPATH',mode,'columns bias, mean DC, DC norm, HP norm, rownorm alignment')
    for j in range(16): print(j,np.round(vals[j],3))
np.savez('/work/morepaths.npz',**paths)
print('\nPortrait summary: unit / wins / mean own logit / own margin / max probability over all probes')
Y=np.stack([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in [1,2,3]])
for j in range(16):
    z=Y[:,j,:]
    competitors=z.copy(); competitors[:,j]=-np.inf
    print(j,int((Y.argmax(2)==j).sum()),round(float(z[:,j].mean()),3),
          round(float((z[:,j]-competitors.max(1)).mean()),3),
          round(float(softmax(Y,axis=2)[:,:,j].max()),3))
print('\nTexture mean logits',np.round(np.load('/work/pass_4.npz')['source__outputs'].mean(0),2))
# Kernel spatial constancy fractions, independent of any image.
for layer in range(2,7):
    X=D[f'conv{layer}_w']
    print('layer',layer,'DC fraction',float((X.mean((2,3),keepdims=True)**2).sum()*X.shape[2]*X.shape[3]/(X**2).sum()))
