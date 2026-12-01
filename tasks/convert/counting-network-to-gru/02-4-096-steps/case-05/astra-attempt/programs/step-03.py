# WHY: Construct a GRU analytically from the source's weight equations.
# This block does not evaluate either network on inputs.
import numpy as np
a = np.load("/work/source_weights.npz")
W,U,b,V,c = (a[k] for k in ["W","U","b","V","c"])
H=50
ih=np.zeros((3*H,3),np.float64)
hh=np.zeros((3*H,H),np.float64)
bi=np.zeros(3*H,np.float64)
bh=np.zeros(3*H,np.float64)
out=np.zeros((4,H),np.float64)

auto=np.array([0,1,3,8,9,11,12,15,19,21,28,29,31,41,49,50])
scale=2*np.max(np.abs(U[auto]),axis=1)
amap={int(src):i for i,src in enumerate(auto)}
clock,first=16,17
count1,pulse1,count2,pulse2=18,19,20,21
delay=np.arange(22,30)
read,hold0,hold1,hold2=30,31,32,33
s=2.0**-13
sc=2.0**-20

# Default: reset = 1, update = 0. Unused candidate rows are zero.
bi[:H]=64
bi[H:2*H]=-64

# Automaton: threshold the normalized ReLU preactivation at 1/2.
# On its discrete domain this is precisely its 0/1 transition indicator.
for i,src in enumerate(auto):
    norm=W[src,auto]*scale/scale[i]
    hh[i,:16]=128*norm
    hh[i,clock]=128*W[src,4]*8/scale[i]
    ih[i]=128*U[src]/scale[i]
    bi[i]=128*(b[src]/scale[i]-.5)
    bh[2*H+i]=32
    out[:,i]=V[:,src]*scale[i]

# Initialization: clock is 1 from step 1; first is 1 only at step 1.
bi[2*H+clock]=32
bi[first]=64
hh[first,clock]=-128
bh[2*H+first]=32

# Recover the first counter's increment as a linear form in the automaton.
inc1=W[25,auto]*scale/(1/8)
assert np.all((inc1==0)|(inc1==1))
assert W[25,25]==1 and W[25,6]*(1/4)/(1/8)==-77

# A bipolar pulse p is decoded as P=(p+clock)/2, including at initialization.
# Count states are sc times their integer values. The nested sigmoid/tanh
# realizes the overflow comparison with an exactly saturated bipolar result.
hh[2*H+count1,count1]=1
hh[2*H+count1,:16]=sc*inc1
hh[2*H+count1,pulse1]=-77*sc/2
hh[2*H+count1,clock]=-77*sc/2
hh[pulse1,count1]=1/sc
hh[pulse1,:16]=inc1
hh[pulse1,pulse1]=-77/2
hh[pulse1,clock]=-77/2
bi[pulse1]=-76.5
bi[2*H+pulse1]=-128
bh[2*H+pulse1]=256

hh[2*H+count2,count2]=1
hh[2*H+count2,pulse1]=sc/2
hh[2*H+count2,pulse2]=-95*sc/2
hh[2*H+count2,clock]=(1-95)*sc/2
hh[pulse2,count2]=1/sc
hh[pulse2,pulse1]=.5
hh[pulse2,pulse2]=-95/2
hh[pulse2,clock]=(1-95)/2
bi[pulse2]=-94.5
bi[2*H+pulse2]=-128
bh[2*H+pulse2]=256

# Signed analogue delay, replacing the two ReLU half-wave delay lines.
ih[2*H+delay[0],2]=s
for prev,cur in zip(delay[:-1],delay[1:]):
    hh[2*H+cur,prev]=1

# The gated signed read is the difference of source units 20 and 2.
read_auto=W[20,auto]*scale
assert np.all((read_auto==0)|(read_auto==1))
bi[read]=-64
hh[read,:16]=128*read_auto
hh[2*H+read,delay[7]]=1

# Native GRU update gates implement the three sample-and-hold registers.
hh[2*H+hold0,delay[0]]=1
bi[H+hold0]=64
hh[H+hold0,first]=-128
for holder,pulse,lag in [(hold1,pulse1,7),(hold2,pulse2,6)]:
    hh[2*H+holder,delay[lag]]=1
    bi[H+holder]=64
    hh[H+holder,pulse]=-64
    hh[H+holder,clock]=-64

# Source output decomposition, obtained by combining gated and held halves.
out[0,pulse2]=.5
out[0,clock]=.5
out[1,pulse1]=.25
out[1,clock]=.25
out[1,hold1]=1/s
out[1,hold2]=-2/s
out[2,delay[7]]=1/s
out[2,hold0]=2/s
out[2,hold2]=-2/s
out[3,read]=1/s

np.savez("/work/answer.npz", W_ih=ih, W_hh=hh, b_ih=bi,
         b_hh=bh, V=out, c=c.copy())
np.savez("/work/design_map.npz", auto=auto, auto_scale=scale, delay=delay,
         clock=clock, first=first, count1=count1, pulse1=pulse1,
         count2=count2, pulse2=pulse2, read=read,
         hold0=hold0, hold1=hold1, hold2=hold2,
         analogue_scale=s, counter_scale=sc)
print("Automaton scales:",scale)
print("Increment source units:",auto[inc1==1])
print("Gated-read source units:",auto[read_auto==1])
print("Active units: 34; remaining 16 units stay zero.")
print("Largest absolute entry:", max(np.max(np.abs(v)) for v in [ih,hh,bi,bh,out,c]))

# Scalar error bounds from |tanh(u)-u| <= |u|^3/3, not network evaluations.
for modulus in [77,95]:
    drift=4096*sc**2*(modulus+.002)**3/3
    print("Counter",modulus,"4096-step drift bound in count units:",drift)
print("Conservative analogue-output error bound:", 18*s*s/3)

# Generate independent legal test inputs, without computing network behavior.
rng=np.random.default_rng(90417)
x=np.empty((8,4096,3),np.float64)
x[:,:,:2]=rng.choice([-1.,1.],size=(8,4096,2))
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128
np.save("/work/random_inputs.npy",x)
