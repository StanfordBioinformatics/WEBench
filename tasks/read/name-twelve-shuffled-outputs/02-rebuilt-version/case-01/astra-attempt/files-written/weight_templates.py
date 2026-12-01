import numpy as np
def transpose_kernels(D,K,out_hw,stride=(1,1),padding=(0,0),dilation=(1,1),groups=1):
    n,co,hi,wi=D.shape; ci=K.shape[1]*groups; ho,wo=out_hw
    R=np.zeros((n,ci,ho,wo))
    for a in range(K.shape[2]):
        iy=np.arange(hi)*stride[0]-padding[0]+a*dilation[0]
        sy=np.where((iy>=0)&(iy<ho))[0]; ty=iy[sy]
        for b in range(K.shape[3]):
            ix=np.arange(wi)*stride[1]-padding[1]+b*dilation[1]
            sx=np.where((ix>=0)&(ix<wo))[0]; tx=ix[sx]
            if not len(sy) or not len(sx): continue
            for g in range(groups):
                cs=slice(g*(co//groups),(g+1)*(co//groups))
                ins=slice(g*(ci//groups),(g+1)*(ci//groups))
                Q=np.einsum("noyx,oi->niyx",D[:,cs][:,:,sy][:,:,:,sx],K[cs,:,a,b],optimize=True)
                R[np.ix_(np.arange(n),np.arange(ci)[ins],ty,tx)]+=Q
    return R

def inverse_kernel(D,K,out_hw,stride=(1,1),padding=(0,0),dilation=(1,1),groups=1,ridge=.1):
    n,co,h,w=D.shape; sy,sx=stride; ci=K.shape[1]*groups; nc=ci*sy*sx
    assert out_hw==(h*sy,w*sx)
    fy=2*np.pi*np.fft.fftfreq(h); fx=2*np.pi*np.fft.fftfreq(w)
    H=np.zeros((h,w,co,nc),complex)
    for a in range(K.shape[2]):
        dy=a*dilation[0]-padding[0]; py=dy%sy; uy=dy//sy
        for b in range(K.shape[3]):
            dx=b*dilation[1]-padding[1]; px=dx%sx; ux=dx//sx
            ph=np.exp(1j*(fy[:,None]*uy+fx[None,:]*ux))
            for g in range(groups):
                os=slice(g*(co//groups),(g+1)*(co//groups))
                ii=np.arange(g*(ci//groups),(g+1)*(ci//groups))*sy*sx+py*sx+px
                H[:,:,os,ii]+=ph[:,:,None,None]*K[os,:,a,b][None,None]
    Dt=np.fft.fft2(D,axes=(-2,-1)).transpose(2,3,1,0)
    HH=H.swapaxes(-1,-2).conj(); gram=HH@H
    lam=ridge*np.trace(gram,axis1=-2,axis2=-1).real/nc
    lam=np.maximum(lam,lam.mean()*.02)
    gram+=lam[:,:,None,None]*np.eye(nc)[None,None]
    X=np.linalg.solve(gram,HH@Dt)
    X=np.fft.ifft2(X.transpose(3,2,0,1),axes=(-2,-1)).real
    return X.reshape(n,ci,sy,sx,h,w).transpose(0,1,4,2,5,3).reshape(n,ci,h*sy,w*sx)

def decoder(W,mode="transpose",center=False,ridge=.5):
    F=W["fc2_w"]-W["fc2_w"].mean(0); C=np.maximum(F,0)@W["fc1_w"]
    yy,xx=np.mgrid[:8,:8]
    D=C[:,:,None,None]*np.exp(-((yy-3.5)**2+(xx-3.5)**2)/(2*.7**2))[None,None]
    histories={}
    for i in [6,5,4,3,2,1]:
        if center: D-=D.mean(0,keepdims=True)
        D=np.maximum(D,0); D/=np.sqrt((D*D).mean((1,2,3),keepdims=True))+1e-12
        histories[i]=D.copy(); K=W[f"conv{i}_w"]
        if i==4:
            if mode=="inverse":
                Kfull=np.zeros((96,96,3,3))
                for g in range(4): Kfull[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24]
                Kfull[np.arange(96),np.arange(96),1,1]+=1
                D=inverse_kernel(D,Kfull,(8,8),padding=(1,1),ridge=ridge)
            else: D=D+transpose_kernels(D,K,(8,8),padding=(1,1),groups=4)
            continue
        if i==3: D=np.repeat(np.repeat(D,2,2),2,3)/4
        kw=dict(out_hw={6:(8,8),5:(8,8),3:(16,16),2:(32,32),1:(64,64)}[i],
                padding={6:(3,0),5:(0,3),3:(2,2),2:(2,1),1:(1,2)}[i],
                stride=(2,2) if i in [1,2] else (1,1),
                dilation=(2,2) if i==3 else (1,1))
        if i==1 or mode=="inverse": D=inverse_kernel(D,K,**kw,ridge=ridge)
        else:
            if mode=="norm": K=K/(np.sum(K*K,axis=(1,2,3),keepdims=True)+1e-8)
            D=transpose_kernels(D,K,**kw)
    return D,histories
