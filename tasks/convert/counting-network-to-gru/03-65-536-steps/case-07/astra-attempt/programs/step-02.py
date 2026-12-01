# WHY: Normalize the supplied weights algebraically and bound counter approximation error;
# no network is evaluated on inputs.
import numpy as np
S = np.load("/work/source_weights.npz")
names = [
"CB_pp","loadA_minus","loadA_plus","minus3","countA","hold0_plus","minus0",
"plus4","holdB_plus","plus5","countB","loadB_plus","minus2","plus1",
"holdB_minus","load0_minus","BB_pp","plus2","BA_mp","load0_plus","holdA_minus",
"CB_mp","CA_pm","loadB_minus","pulseB","AB_mp","AC_pm","minus4","BB_mm",
"clock","read_plus","AB_pp","pulseA","plus0","boot","read_minus","AC_mm","BC_pm",
"hold0_minus","plus3","CC_mm","minus5","minus1","holdA_plus"]
scales = np.array([
.125,1,.25,.5,.125,1,1,16,.5,2,1,.0625,16,.0625,4,.5,
.125,.125,16,4,4,16,.0625,.125,4,4,16,16,4,.0625,4,4,
.0625,4,.125,4,.0625,.0625,.0625,4,4,1,.5,.0625])
A=S["W"]*scales[None,:]/scales[:,None]
B=S["U"]/scales[:,None]
d=S["b"]/scales
C=S["V"]*scales[None,:]
for i,name in enumerate(names):
    terms=[f"{A[i,j]:g}*{names[j]}" for j in np.flatnonzero(A[i])]
    terms += [f"{B[i,j]:g}*x{j}" for j in np.flatnonzero(B[i])]
    if d[i]: terms.append(f"{d[i]:g}")
    print(name, "= ReLU(" + " + ".join(terms)+")", "out", C[:,i].tolist())
for modulus,eps in [(64,2e-4),(98,1.4e-4)]:
    # tanh(u) >= u-u^3/3: error in decoded counts before the last increment.
    bound=eps**2*((modulus-1)*modulus/2)**2/3
    margin=1e6*eps*(.5-bound)
    print("Counter", modulus, "decoded error bound", bound,
          "minimum overflow detector argument magnitude", margin)
np.savez("/work/normalized_source.npz", W=A,U=B,b=d,V=C,c=S["c"],
         names=np.array(names),scales=scales)
