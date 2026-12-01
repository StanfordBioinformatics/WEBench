# WHY: Inspect exact reduced equations and available solvers to construct a domain-wide LP/MILP verification model.
import numpy as np,pickle,importlib.util
d=pickle.load(open("/work/symbolic.pkl","rb"))
for l in range(3):
    Z=d["records"][l]["Z"]["A"]; D=d["records"][l]["D"]
    print("L",l+1,"D",D)
    for i in [0,1,6]:
        z=Z[i]; k=int(d["kinds"]["A"][l,i])
        print("unit",i,"kind",k,"b",float(z[0]/D),"xcoef",np.array(z[1:17],float)/D,
              "gcoef unique",np.unique(np.array(z[17:],float)/D)[:30],
              "bounds",tuple(float(t/D) for t in d["records"][l]["bounds"]["A"][i][:2]))
    print("group upper quantiles",np.quantile([gd["upper"] for gd in d["metadata"][l]],[0,.5,1]))
for n in "AB":
    v=np.array(d["out"][n][0],float)/d["outD"]
    print(n,"output constant",v[0],"x",v[1:17],"coefficient abs max",np.max(abs(v[17:])))
print("available", {name:importlib.util.find_spec(name) is not None for name in ["highspy","gurobipy","pyscipopt","z3"]})
