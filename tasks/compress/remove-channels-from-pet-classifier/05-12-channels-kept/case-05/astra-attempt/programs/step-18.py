# WHY: Materialize the selected weight-only design and prepare valid synthetic inputs for a non-tuning diagnostic.
import numpy as np
from scipy.special import ndtr
import hashlib,json
D=np.load("/work/folded.npz")
prob=np.load("/work/tensor_problem_robust.npz")
name=open("/work/best_robust_name.txt").read()
sol=np.load(f"/work/robust_{name}.npz")
C=sol["R"]@prob["H"]
F=D["K"].reshape(128,-1)
beta=np.asarray(W["bn6_beta"],dtype=np.float64)
gamma=np.asarray(W["bn6_gamma"],dtype=np.float64)
t=sol["t"]
P=sol["P"]
def constant_coefficient(t):
    return np.exp(-.5*t*t)/np.sqrt(2*np.pi)+t*ndtr(t)
source_constant=gamma*constant_coefficient(beta/gamma)
candidate_constant=constant_coefficient(t)
arrays={
    "conv6_w":np.asarray((C@F).reshape(12,128,7,1),dtype=np.float64),
    "conv6_b":np.asarray(C@(D["b"]-beta)+t,dtype=np.float64),
    "fc1_w":np.asarray(P,dtype=np.float64),
    "fc1_b":np.asarray(D["d"]+D["A"]@source_constant-P@candidate_constant,dtype=np.float64)
}
for key,a in arrays.items():
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=1e6
    print(key,a.shape,a.dtype,"maximum magnitude",float(np.max(np.abs(a))))
np.savez("/work/answer.npz",**arrays)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("frozen answer SHA256",digest)
json.dump({"selected_weight_solution":name,"tensor_relative_squared_error":float(sol["loss"]),
           "sha256":digest,"behavior_used_for_selection":False},
          open("/work/final_design.json","w"),indent=2)
# No network is evaluated here. These are merely four valid, artificial inputs.
rng=np.random.default_rng(20260417)
fy=np.fft.fftfreq(64)[:,None]
fx=np.fft.rfftfreq(64)[None,:]
radius=np.sqrt(fy*fy+fx*fx)
images=[]
for i,exponent in enumerate([.8,1.2,1.6,2.0]):
    noise=rng.normal(size=(3,64,64))
    spectrum=np.fft.rfft2(noise,axes=(-2,-1))
    spectrum*=((radius+.025)**(-exponent))[None,:,:]
    img=np.fft.irfft2(spectrum,s=(64,64),axes=(-2,-1))
    img-=img.mean(axis=(-2,-1),keepdims=True)
    img/=img.std(axis=(-2,-1),keepdims=True)
    img=.7*img+.3*img.mean(axis=0,keepdims=True)
    img+=rng.uniform(-.4,.4,size=(3,1,1))
    images.append(2*np.tanh(.6*img))
images=np.array(images,dtype=np.float64)
np.save("/work/diagnostic_inputs.npy",images)
print("diagnostic inputs",images.shape,"range",images.min(),images.max())
