
def carry_coeff():
    T=np.zeros((64,3,5,3))
    prod=np.einsum('oiyx,icpq->ocyxpq',W['conv2_w'],E,optimize=True)
    for y in range(5):
        for x in range(3):
            for p in range(3):
                for q in range(3):
                    T[:,:,min(4,max(0,y+p-1)),min(2,max(0,x+q-1))]+=prod[:,:,y,x,p,q]
    return T
T=carry_coeff()
coarsefft=(2*np.arange(K))%K
Tf=np.fft.fft2(T,s=(K,K))[:,:,coarsefft,:][:,:,:,coarsefft]
Tw=(abs(Tf)**2).sum(0)
