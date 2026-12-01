# WHY: Write the analytically specified 44-unit GRU and generate independent validation inputs without running any network.
import numpy as np, hashlib, json
S=np.load("/work/sources.npz"); K=np.load("/work/common_linear.npz"); R=np.load("/work/selected_reduction.npz")
H=44; d=13; scale=1e-4
wi=np.zeros((3,H,8)); wh=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H))
V=np.zeros((8,H)); c=np.concatenate([S["A_c"],S["B_c"]])
# Constant reset=1 and update=0; small-amplitude tanh implements the linear recurrence.
bi[0,:d]=50.; bi[1,:d]=-50.
wi[2,:d]=scale*R["B"]
wh[2,:d,:d]=R["M"]
bi[2,:d]=scale*R["b"]
mapping=K["U"]@R["T"]/scale
core_offset=d; linear_offset=0
for pi,p in enumerate(["A","B"]):
    part=np.load("/work/"+p+"_partition.npz")
    core=part["core"]; lin=part["lin"]; nc=len(core); nl=len(lin)
    ids=np.arange(core_offset,core_offset+nc)
    source_wi=S[p+"_W_ih"].reshape(3,64,8)
    source_wh=S[p+"_W_hh"].reshape(3,64,64)
    source_bi=S[p+"_b_ih"].reshape(3,64); source_bh=S[p+"_b_hh"].reshape(3,64)
    map_p=mapping[linear_offset:linear_offset+nl]
    for g in range(3):
        wi[g,ids]=source_wi[g,core]
        wh[g][np.ix_(ids,ids)]=source_wh[g][np.ix_(core,core)]
        wh[g,ids,:d]=source_wh[g][np.ix_(core,lin)]@map_p
        bi[g,ids]=source_bi[g,core]; bh[g,ids]=source_bh[g,core]
    V[4*pi:4*pi+4,:d]=S[p+"_V"][:,lin]@map_p
    V[4*pi:4*pi+4,ids]=S[p+"_V"][:,core]
    core_offset+=nc;linear_offset+=nl
out=dict(W_ih=wi.reshape(3*H,8),W_hh=wh.reshape(3*H,H),
         b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
assert core_offset==44 and all(np.isfinite(a).all() and np.max(abs(a))<=1e8 for a in out.values())
np.savez("/work/answer.npz",**out)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("Frozen candidate SHA256:",digest)
print("Parameters",sum(a.size for a in out.values()),"max magnitude",max(np.max(abs(a)) for a in out.values()))
# Public-law input generation only. These inputs will be evaluated exclusively by EXECUTE.
rng=np.random.default_rng(492751)
X=np.zeros((80,256,8),dtype=np.float64)
for i in range(len(X)):
    for j in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49)); value=int(rng.integers(-64,65))
            X[i,t:min(t+length,256),j]=value/64; t+=length
    for j in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,j]=rng.integers(-a,a+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))*(1 if rng.random()<.5 else -1)/64
            u=rng.random(); factor=1 if u<.5 else (-1 if u<.75 else 0)
            X[i,t:min(256,t+length),6]=a
            X[i,t:min(256,t+length),7]=factor*a
            t+=length
        else:
            t+=1
np.save("/work/validation_inputs.npy",X)
for j in range(16):
    np.save(f"/work/validation_{j:02d}.npy",X[5*j:5*j+5])
with open("/work/design_record.json","w") as f:
    json.dump({"sha256":digest,"selection":"weight-only covariance-balanced reduction",
               "shared_units":13,"nonlinear_A":15,"nonlinear_B":16,
               "scale":scale,"validation_seed":492751},f)
print("Saved 80 validation sequences in 16 five-sequence batches.")
