# WHY: Build class-specific RGB directions by transposed weight products and positive-cone projections, with no source-network execution.
import numpy as np
from scipy.signal import convolve2d
w=np.load('/work/weights.npz')
def transpose(q,k,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    no,ni,kh,kw=k.shape
    if dilation!=1:
        kd=np.zeros((no,ni,(kh-1)*dilation+1,(kw-1)*dilation+1))
        kd[:,:,::dilation,::dilation]=k
        k=kd
    H,W=shape
    out=np.zeros((ni*groups,H,W))
    for g in range(groups):
        for o in range(g*(no//groups),(g+1)*(no//groups)):
            a=np.zeros(((q.shape[1]-1)*stride+1,(q.shape[2]-1)*stride+1))
            a[::stride,::stride]=q[o]
            for i in range(ni):
                b=convolve2d(a,k[o,i],mode='full')
                ph,pw=pad
                sub=b[ph:ph+H,pw:pw+W]
                out[g*ni+i,:sub.shape[0],:sub.shape[1]]+=sub
    return out
def scale(q):
    return q/max(np.sqrt(np.mean(q*q)),1e-12)
F=w['fc2_w']-w['fc2_w'].mean(0)
allmaps=[]
for u in range(12):
    v=np.maximum(F[u]@w['fc1_w'],0)
    q=np.zeros((128,8,8));q[:,4,4]=v
    for i,pad,groups in [(6,(3,0),1),(5,(0,3),1)]:
        q=scale(np.maximum(transpose(q,w[f'conv{i}_w'],(8,8),pad=pad,groups=groups),0))
    q=scale(np.maximum(q+transpose(q,w['conv4_w'],(8,8),pad=(1,1),groups=4),0))
    q=np.repeat(np.repeat(q,2,1),2,2)/4
    q=scale(np.maximum(transpose(q,w['conv3_w'],(16,16),pad=(2,2),dilation=2),0))
    q=scale(np.maximum(transpose(q,w['conv2_w'],(32,32),stride=2,pad=(2,1)),0))
    rgb=transpose(q,w['conv1_w'],(64,64),stride=2,pad=(1,2))
    allmaps.append(rgb)
maps=np.stack(allmaps)
np.save('/work/spatial_backprojections.npy',maps)
chars=np.array(list(" .:-=+*#%@"))
for u,rgb in enumerate(maps):
    lum=rgb.mean(0)
    small=lum.reshape(16,4,16,4).mean((1,3))
    z=(small-small.mean())/max(small.std(),1e-12)
    ids=np.clip((z*2+4.5).astype(int),0,9)
    print("\nUNIT",u,"RGB mean",np.round(rgb.mean((1,2)),4),"norm",round(float(np.sqrt((rgb*rgb).sum())),3))
    for row in ids: print("".join(chars[row]))
