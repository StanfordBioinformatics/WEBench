# WHY: Contract downstream convolution kernels into class-specific weight tensors and measure their alignment through the conv4 residual branch.
import numpy as np
from scipy.signal import convolve2d
from scipy.ndimage import gaussian_filter
z=np.load('/work/weights.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=180)
C=z['fc2_w']-z['fc2_w'].mean(0); F=z['fc1_w']
A=z['conv6_w'][:,:,:,0]; B=z['conv5_w'][:,:,0,:]; V=z['conv4_w']
heads={'signed':C@F,'positive_fc2':np.maximum(C,0)@F,'positive_fc1_direction':np.maximum(C@F,0)}
save={}
for name,H in heads.items():
    T=np.einsum('jo,omv,mih->jivh',H,A,B,optimize=True)
    T-=T.mean(0)
    for sigma in [0,.5,1,2]:
        D=gaussian_filter(T,(0,0,sigma,sigma)) if sigma else T.copy()
        Kd=np.zeros((16,96,9,9))
        for dy in range(3):
            for dx in range(3):
                for g in range(4):
                    sl=slice(24*g,24*(g+1))
                    Kd[:,sl,dy:dy+7,dx:dx+7]+=np.einsum('johw,oi->jihw',D[:,sl],V[sl,:,dy,dx],optimize=True)
        orig=np.pad(D,((0,0),(0,0),(1,1),(1,1)))
        norm2=np.sum(D*D,(1,2,3))
        support=np.sum(Kd*orig,(1,2,3))/norm2
        mag=np.sqrt(np.sum(Kd*Kd,(1,2,3))/norm2)
        G=np.einsum('jchw,kchw->jk',D,D)
        N=np.sqrt(np.diag(G)); Gn=G/(N[:,None]*N[None,:])
        cross=np.einsum('jchw,kchw->jk',orig,Kd)/(N[:,None]*N[None,:])
        inv=np.linalg.pinv(Gn+.1*np.eye(16))
        print(name,'smooth',sigma)
        print('self support:',support)
        print('branch gain:',mag)
        print('decorrelated self:',np.diag(inv@cross))
        save[name+str(sigma)]=np.array([support,mag,np.diag(inv@cross)])
np.savez('/work/spatial_diagnostics.npz',**save)
