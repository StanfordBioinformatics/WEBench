# WHY: Compute readout-to-filter path summaries and intrinsic filter descriptors, without evaluating the network on inputs.
import numpy as np
z=np.load('/work/weights_copy.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=170)
groups=[[0,1,3,4],[2,5,6,7]]
D=z['fc2_w']@z['fc1_w']
for g in groups:D[g]-=D[g].mean(0)
B=z['conv1_w']; flat=B.reshape(32,-1)
# Descriptors are functions of filters, not activations for an image.
dc=B.sum((2,3))
luma=B.sum(1)
spatial=luma-luma.mean((1,2),keepdims=True)
feat=np.stack([
    dc.sum(1),dc[:,0]-dc[:,2],dc[:,1]-(dc[:,0]+dc[:,2])/2,
    np.linalg.norm(flat,axis=1),
    np.sqrt((spatial**2).sum((1,2))),
    np.sqrt((np.diff(luma,axis=1)**2).sum((1,2))+(np.diff(luma,axis=2)**2).sum((1,2))),
    np.linalg.norm(dc,axis=1)],1)
feat=(feat-feat.mean(0))/(feat.std(0)+1e-9)
print("Descriptors: brightness-DC, red-blue-DC, green-DC, filter norm, luminance edge, high-frequency, DC norm")
for mechanism in ['signed','positive','energy']:
    E=D.copy()
    for i in [6,5,4,3,2]:
        b=z[f'conv{i}_w']
        if mechanism=='signed': M=b.sum((2,3))
        elif mechanism=='positive': M=np.maximum(b,0).sum((2,3))
        else: M=(b*b).sum((2,3))
        if i==4:
            m=np.zeros((96,96))
            for g in range(4):m[24*g:24*g+24,24*g:24*g+24]=M[24*g:24*g+24]
            M=m
            M+=np.eye(96)
        M=M/(np.linalg.norm(M,axis=1,keepdims=True)+1e-12)
        E=E@M
        # Remove a common channel direction; no data-dependent gates are used.
        E=E-E.mean(1,keepdims=True)
    E=E/(np.linalg.norm(E,axis=1,keepdims=True)+1e-12)
    print(mechanism,"\n",E@feat/np.sqrt(32))
    print("top conv1 channels per class",[list(np.argsort(e)[-5:][::-1]) for e in E])
