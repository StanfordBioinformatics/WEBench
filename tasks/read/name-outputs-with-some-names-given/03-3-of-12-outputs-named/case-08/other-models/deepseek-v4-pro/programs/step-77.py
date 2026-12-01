# WHY: Analyze pass_6 outputs for cat inputs to assign units within group B.
import numpy as np

data = np.load('/work/pass_6.npz')
outputs = data['source__outputs']  # 16x12
# Inputs: 0:Siamese, 1:Birman, 2:Ragdoll, 3:BSH, 4:RB, 5:Mau
print("Logits for group B units (1,2,7) for cat inputs 3 (BSH), 4 (RB), 5 (Mau):")
for u in [1,2,7]:
    print(f"Unit {u}: BSH={outputs[3,u]:.4f}, RB={outputs[4,u]:.4f}, Mau={outputs[5,u]:.4f}")

# Also check which unit has max for each input
print("\nFor each cat input, which unit gives max logit?")
for i in [3,4,5]:
    max_u = np.argmax(outputs[i])
    print(f"Input {i}: max unit {max_u} with logit {outputs[i,max_u]:.4f}")

# For group C dogs: inputs 6:Pom, 7:Shiba, 8:Wheaten
print("\nLogits for group C units (9,10,11) for dog inputs 6 (Pom), 7 (Shiba), 8 (Wheaten):")
for u in [9,10,11]:
    print(f"Unit {u}: Pom={outputs[6,u]:.4f}, Shiba={outputs[7,u]:.4f}, Wheaten={outputs[8,u]:.4f}")

# For group D: inputs 9:GSP, 10:Leon, 11:Staffie
print("\nLogits for group D units (5,6,8) for dog inputs 9 (GSP), 10 (Leon), 11 (Staffie):")
for u in [5,6,8]:
    print(f"Unit {u}: GSP={outputs[9,u]:.4f}, Leon={outputs[10,u]:.4f}, Staffie={outputs[11,u]:.4f}")
