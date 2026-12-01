# WHY: write the candidate x* and sanity-check the output difference at x* via EXECUTE
import numpy as np, json
xs = np.load("/work/xstar.npy")
print(list(xs))
json.dump({"networks":["net_a","net_b"],"inputs":[[float(v) for v in xs]],
           "return":["outputs"]}, open("/work/exec1.json","w"))
np.save("/work/inputs1.npy", xs.reshape(1,16))
