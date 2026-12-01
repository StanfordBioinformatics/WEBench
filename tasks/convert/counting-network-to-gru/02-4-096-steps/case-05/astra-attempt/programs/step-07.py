# WHY: Generate additional legal validation inputs and evaluate scalar analytic bounds.
# No network is run, and the candidate weights are unchanged.
import numpy as np
T=4096
x=np.empty((8,T,3),np.float64)
symbols=np.array([[1,1],[1,-1],[-1,1],[-1,-1]],np.float64)
for i in range(4):
    x[i,:,:2]=symbols[i]
    x[i,:,2]=1 if i%2==0 else -1
t=np.arange(T)
x[4,:,:2]=symbols[t%4]
x[5,:,:2]=symbols[(t//77)%4]
x[6,:,:2]=symbols[(t//95)%4]
x[7,:,:2]=symbols[(t//2+t//13)%4]
x[4,:,2]=np.where(t%2==0,1.,-1.)
x[5,:,2]=np.where((t//77)%2==0,1.,-1.)
x[6,:,2]=(2*(t%128)-127)/128
x[7,:,2]=np.where(t%3==0,0.,np.where(t%3==1,1.,-1.))
np.save("/work/stress_inputs.npy",x)
rng=np.random.default_rng(775309)
r=np.empty((8,T,3),np.float64)
r[:,:,:2]=rng.choice([-1.,1.],size=(8,T,2))
r[:,:,2]=(2*rng.integers(0,128,size=(8,T))-127)/128
np.save("/work/random_inputs_2.npy",r)

sc=2.**-20
delta=T*sc**2*95**3/3
# Scalar bound for the nested threshold; not a hidden activation on an input.
saturation_margin=128*np.tanh((.5-delta)/2)
print("Uniform counter drift bound:",delta)
print("Minimum magnitude of bipolar threshold's tanh argument:",saturation_margin)
print("Full analogue-output bound, including all three registers:",
      28*(2.**-13)**2/3)
