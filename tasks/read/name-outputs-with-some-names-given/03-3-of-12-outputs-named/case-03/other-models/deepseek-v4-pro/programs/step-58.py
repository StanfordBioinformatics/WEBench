# WHY: Analyze the spatial and color distribution of the linearized input sensitivity for each unit to find breed-specific patterns.
import numpy as np

sens = np.load('/work/sensitivities.npy')  # (12, 12288)
sens_reshaped = sens.reshape(12, 3, 64, 64)

# Color sensitivity
color_sens = np.sum(np.abs(sens_reshaped), axis=(2,3))
color_norm = color_sens / color_sens.sum(axis=1, keepdims=True)
print("Normalized color sensitivity (R, G, B):")
for u in range(12):
    print(f" unit {u}: R={color_norm[u,0]:.3f}, G={color_norm[u,1]:.3f}, B={color_norm[u,2]:.3f}")

# Spatial center of mass
spatial_sens = np.sum(np.abs(sens_reshaped), axis=1)  # (12, 64, 64)
total = np.sum(spatial_sens, axis=(1,2))
x_mesh = np.arange(64).reshape(1, 1, 64)
y_mesh = np.arange(64).reshape(1, 64, 1)
cx = np.sum(spatial_sens * x_mesh, axis=(1,2)) / total
cy = np.sum(spatial_sens * y_mesh, axis=(1,2)) / total
print("\nSpatial center (cx, cy):")
for u in range(12):
    print(f" unit {u}: cx={cx[u]:.2f}, cy={cy[u]:.2f}")

# Spread
var_x = np.sum(spatial_sens * (x_mesh - cx.reshape(12,1,1))**2, axis=(1,2)) / total
var_y = np.sum(spatial_sens * (y_mesh - cy.reshape(12,1,1))**2, axis=(1,2)) / total
print("\nSpatial variance (var_x, var_y):")
for u in range(12):
    print(f" unit {u}: var_x={var_x[u]:.2f}, var_y={var_y[u]:.2f}")
