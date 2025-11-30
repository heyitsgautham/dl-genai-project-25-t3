import json
import matplotlib.pyplot as plt
import numpy as np
import os

# Paths
json_path = "results/model_results.json"
output_path = "results/plots/model_results.png"

os.makedirs("results/plots", exist_ok=True)

# Load scores
with open(json_path, "r") as f:
    data = json.load(f)

models = []
scores = []

for model, metrics in data.items():
    if "validation_f1" in metrics:
        models.append(model)
        scores.append(metrics["validation_f1"])

# Convert snake_case → Nice labels
def clean_name(name):
    return name.replace("_", " ").title()

models_clean = [clean_name(m) for m in models]

# Plot
plt.figure(figsize=(14, 7))
bars = plt.bar(models_clean, scores)
plt.xticks(rotation=45, ha="right")
plt.ylabel("Validation F1 Score")
plt.title("Model Score Comparison")

# Highlight best model
best_idx = np.argmax(scores)
bars[best_idx].set_color("orange")

plt.tight_layout()
plt.savefig(output_path, dpi=300)

print(f"Plot saved to {output_path}")
