# WHY: Examine outputs of answer_alpha_lp candidate on random inputs.
import numpy as np

data = np.load('/work/pass_2.npz')
outputs = data['answer_alpha_lp__outputs']  # (16,20)
fc1 = data['answer_alpha_lp__fc1']  # (16,128)

preds = np.argmax(outputs, axis=1)
print("Predicted classes (alpha_lp):", preds)
print("Outputs sample 0:", outputs[0])

srcs = {15,16,18,7,5,10,12,9,8,4}
for i in range(16):
    if preds[i] in srcs:
        print(f"Sample {i}: predicted source {preds[i]} (bad)")
    else:
        print(f"Sample {i}: predicted {preds[i]}")
