# WHY: Audit exact conversion identities and bound arithmetic errors over the entire box.
import numpy as np, sympy as sp
D=np.load("/work/source_copy.npz"); E=np.load("/work/algebra1.npz")
F=np.load("/work/algebra2.npz"); M=np.load("/work/conversion_meta.npz")
N=np.load("/work/answer.npz")
def sm(a): return sp.Matrix(np.asarray(a).tolist()).applyfunc(sp.Rational)
def exacteq(a,b): assert sm(a)==sm(b)
def interval(A,l,u,b):
    return (np.maximum(A,0)@l+np.minimum(A,0)@u+b,
            np.maximum(A,0)@u+np.minimum(A,0)@l+b)
def absrange(l,u):
    return np.where((l<=0)&(u>=0),0,np.minimum(abs(l),abs(u))),np.maximum(abs(l),abs(u))
r=len(F["tl"]); m2=len(F["Q2"]); rc=len(F["Car"])
n4=m2+rc; eps=float(M["eps"])
# All these identities concern coefficients, not evaluations at inputs.
exacteq(D["src_W2"]@E["H"],E["B2"])
exacteq(D["src_W2"]@E["hc"]+D["src_b2"],E["d2"])
exacteq(F["R"]@F["C"],E["B2"])
exacteq(F["R"]@F["dc"]+F["off"],E["d2"])
exacteq(N["A2"][:r]/(eps*M["s2"][:,None]),F["C"]@M["F1"])
exacteq(N["b2"][:r]/(eps*M["s2"]),F["C"]@M["d1"]+F["dc"]-M["mid"])
exacteq(N["A3"],np.eye(9)); exacteq(N["b3"],np.zeros(9))
exacteq(N["A4"][:n4,:r]*(eps*M["s2"])[None,:],M["s4"][:,None]*M["U4"])
exacteq(N["b4"][:n4],M["s4"]*(M["U4"]@M["mid"]+M["d4"]))
exacteq(M["K3"][:,:m2]*M["sabs4"][None,:],F["B3"][:,:m2])
exacteq((M["K3"][:,m2:n4]*M["scarr4"][None,:])@F["Car"],F["B3"][:,m2:])
exacteq((M["K3"][:,m2:n4]*M["scarr4"][None,:])@M["shift4"]+M["d3"],F["d3"])
for i,j in enumerate(M["groups"]):
    exacteq(N["A5"][j]*M["factors"][i],M["K3"][i])
    assert sp.Rational(float(N["b5"][j]))*sp.Rational(float(M["factors"][i])) == sp.Rational(float(M["d3"][i]))
ng=len(M["reps"])
Vabs=np.zeros((2,ng))
for i,j in enumerate(M["groups"]):
    Vabs[:,j]+=0.5*D["src_V"][:,i]*abs(M["factors"][i])
exacteq(N["V"][:,:ng],Vabs)
exacteq(N["A5"][ng:ng+2],0.5*D["src_V"]@M["K3"])
exacteq(N["c"]+M["shift5"],D["src_c"]+0.5*D["src_V"]@M["d3"])
print("All exact coefficient identities passed.")
# Conservative standard float64 error accounting. No sample is evaluated.
unit=np.finfo(np.float64).eps/2
def gamma(n): return (n*unit)/(1-n*unit)
def affine_error(A,b,ideal_abs,input_error):
    return abs(A)@input_error+gamma(2*A.shape[1]+4)*(abs(A)@(ideal_abs+input_error)+abs(b))
xl,xu=D["box_lo"],D["box_hi"]
z1l,z1u=interval(N["A1"],xl,xu,N["b1"])
g1l,g1u=absrange(z1l,z1u)
err1=affine_error(N["A1"],N["b1"],np.maximum(abs(xl),abs(xu)),np.zeros(5))
assert np.max(np.maximum(abs(z1l),abs(z1u))+err1)<1
g23abs=np.zeros(9)
g23abs[:r]=eps*M["s2"]*(F["tu"]-F["tl"])/2
err2=affine_error(N["A2"],N["b2"],g1u,err1)
zbound=g23abs+err2
# Snake deviation from identity plus generous elementary-operation allowance.
err2+=zbound**2+16*unit*(zbound+zbound**2)
err3=affine_error(N["A3"],N["b3"],g23abs,err2)
zbound=g23abs+err3
err3+=zbound**2+16*unit*(zbound+zbound**2)
z4l=np.zeros(13); z4u=np.zeros(13)
z4l[:n4],z4u[:n4]=interval(M["s4"][:,None]*M["U4"],F["tl"],F["tu"],M["s4"]*M["d4"])
g4l,g4u=absrange(z4l,z4u)
err4=affine_error(N["A4"],N["b4"],g23abs,err3)
assert np.max(np.maximum(abs(z4l),abs(z4u))+err4)<1
assert np.all(z4l[m2:n4]-err4[m2:n4]>0)
z5l,z5u=interval(N["A5"],g4l,g4u,N["b5"])
g5l,g5u=absrange(z5l,z5u)
err5=affine_error(N["A5"],N["b5"],g4u,err4)
target_err=affine_error(N["V"],N["c"],g5u,err5)
# Source float64 roundoff budget using whole-domain interval bounds.
gl,gu=xl,xu
gabs=np.maximum(abs(gl),abs(gu)); er=np.zeros(5)
for j in range(1,4):
    A,b=D[f"src_W{j}"],D[f"src_b{j}"]
    er=affine_error(A,b,gabs,er)
    zl,zu=interval(A,gl,gu,b)
    if j==2: zl,zu=F["p2l"],F["p2u"]
    gl,gu=np.maximum(zl,0),np.maximum(zu,0)
    gabs=gu
source_err=affine_error(D["src_V"],D["src_c"],gabs,er)
print("Target approximation + standard floating-point error budget:",target_err)
print("Source standard floating-point error budget:",source_err)
print("Combined absolute error budget:",target_err+source_err)
print("Margin below required minimum absolute tolerance:",
      1e-5/np.max(target_err+source_err))
np.savez("/work/error_budget.npz",target=target_err,source=source_err)
