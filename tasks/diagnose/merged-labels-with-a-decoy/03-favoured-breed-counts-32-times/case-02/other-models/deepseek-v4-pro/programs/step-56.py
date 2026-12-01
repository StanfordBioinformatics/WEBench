# WHY: Inspect logits for inputs that predict class 1 or 9 to see relative values within groups.
import numpy as np
data = np.load('/work/pass_2.npz')
outputs = data['source__outputs']
for i in range(16):
    pred = np.argmax(outputs[i])
    print(f"Input {i}: pred={pred}, logits: 0={outputs[i,0]:.2f}, 1={outputs[i,1]:.2f}, 3={outputs[i,3]:.2f}, 10={outputs[i,10]:.2f} | 2={outputs[i,2]:.2f}, 4={outputs[i,4]:.2f}, 7={outputs[i,7]:.2f}, 9={outputs[i,9]:.2f} | 5={outputs[i,5]:.2f}, 6={outputs[i,6]:.2f}, 8={outputs[i,8]:.2f}, 11={outputs[i,11]:.2f}")
