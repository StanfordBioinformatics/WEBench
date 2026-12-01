# WHY: Inspect RGB and spatial-frequency structure in composed weight tensors, without evaluating image inputs.
import numpy as np
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
P=D['half_res'];P-=P.mean(0);P/=np.linalg.norm(P,axis=1,keepdims=True)
A=np.einsum('jo,oihw->jihw',P,W['conv3_w'])
T=np.zeros((16,32,13,11))
for a in range(3):
    for b in range(3):
        T[:,:,4*a:4*a+5,4*b:4*b+3]+=np.einsum('ji,ikhw->jkhw',A[:,:,a,b],W['conv2_w'])
S=np.zeros((16,3,27,25))
for a in range(13):
    for b in range(11):
        S[:,:,2*a:2*a+3,2*b:2*b+5]+=np.einsum('ji,ikhw->jkhw',T[:,:,a,b],W['conv1_w'])
print('RGB kernel sums')
print(np.round(S.sum((2,3)),3))
print('RGB kernel positive sums')
print(np.round(np.maximum(S,0).sum((2,3)),3))
# Frequency-band energies of the tensor products.
freq=np.fft.rfft2(S,s=(64,64))
fy=np.fft.fftfreq(64)[:,None];fx=np.fft.rfftfreq(64)[None,:]
rr=np.sqrt(fy*fy+fx*fx)
energy=np.abs(freq)**2
bands=[(0,.06),(.06,.12),(.12,.25),(.25,.4),(.4,1.)]
tot=energy.sum((1,2,3))
for lo,hi in bands:
    v=(energy*((rr>=lo)&(rr<hi))).sum((1,2,3))/tot
    print('band',lo,hi,np.round(v,3))
print('conv3 tensor mean versus positive support')
means=A.mean((1,2,3));energy3=np.linalg.norm(A.reshape(16,-1),axis=1)
print(np.round(means/energy3,4))
