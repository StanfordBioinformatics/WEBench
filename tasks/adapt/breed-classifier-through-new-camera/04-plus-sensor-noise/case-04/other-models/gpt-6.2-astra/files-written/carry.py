
# Correction: ReLU(z)=(z+|z|)/2. Carry the missed linear half of the hinge term
# downstream, with a taper for filters that already used a one-sided slope.
# Dampen the carry for the angular spread of the proxy directions.
L=(1-dhinge[:,None])*coefs[:,0]+(1+dhinge[:,None])*coefs[:,1]
# Center through bias-coordinate and norm matching of proxy vs target affine tensors.
KW=np.c_[WY,BY]
lens=np.sqrt(np.einsum('ij,jk,ik->i',KW,Gc,KW))
dcKW=KW@Gc[:,-1]
m0=habs+dhinge*(qh-qbar)
mproxy=np.zeros(3)
for c in range(3):
    targ=np.zeros(46); targ[c*15+7]=1; targ[-1]=-qh[c]
    lensratio=lens/np.sqrt(quad(targ,Gc))
    mproxy[c]=.5*L[c]@(dcKW+lensratio*habs[c])
# Mix these nearly equal ways of centering to allow for differences in absolute-value shape.
mproxy=.8*mproxy+.2*m0
# Resample the conv1 offsets onto the stride-2 proxy lattice, preserving DC and first spatial moments.
py=np.maximum(0,1-abs(np.arange(-1,2)[:,None]/2-np.arange(-1,2)[None,:]))
px=np.maximum(0,1-abs(np.arange(-2,3)[:,None]/2-np.arange(-1,2)[None,:]))
carry=U.reshape(32,3,3,5)*(.41*tap*Hd)[:,:,None,None]
E=np.einsum('icyx,yp,xq->icpq',carry,py,px)
def do_carry(w2):
    # Compose conv2 with E: w2[o,i,y,x] E[i,c,p,q] to a sensor-hinge coefficient.
    # A shift outside conv2's available footprint is folded to the nearest supported offset.
    T=np.zeros((64,3,5,3))
    prod=np.einsum('oiyx,icpq->ocyxpq',w2,E,optimize=True)
    for y in range(5):
        for x in range(3):
            for p in range(3):
                for q in range(3):
                    T[:,:,min(4,max(0,y+p-1)),min(2,max(0,x+q-1))]+=prod[:,:,y,x,p,q]
    delta=np.einsum('ocyx,cj->ojyx',T,L)
    mask2y=np.mean((np.arange(0,32,2)[:,None]+np.arange(-2,3)[None,:]>=0)&(np.arange(0,32,2)[:,None]+np.arange(-2,3)[None,:]<32),0)
    mask2x=np.mean((np.arange(0,32,2)[:,None]+np.arange(-1,2)[None,:]>=0)&(np.arange(0,32,2)[:,None]+np.arange(-1,2)[None,:]<32),0)
    off=-np.einsum('ocyx,c,y,x->o',T,mproxy,mask2y,mask2x)
    return delta,off
delta,off=do_carry(W['conv2_w'])
def design():
    a=first()
    a['conv2_w']+=delta
    a['conv2_b']+=off
    return a
