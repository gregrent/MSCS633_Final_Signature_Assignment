from aif360.datasets import GermanDataset
from aif360.metrics import ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Load dataset
dataset = GermanDataset()
train, test = dataset.split([0.7], shuffle=True)

# Privileged and unprivileged groups
privileged_groups = [{'sex': 1}]
unprivileged_groups = [{'sex': 0}]

# Original model (no mitigation)
orig_model = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(solver='liblinear'))
])
orig_model.fit(train.features, train.labels.ravel())
pred_orig = orig_model.predict(test.features)

# Apply Reweighing
rw = Reweighing(unprivileged_groups=unprivileged_groups, privileged_groups=privileged_groups)
train_transf = rw.fit_transform(train)

# Mitigated model (Reweighed data)
mitigated_model = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(solver='liblinear'))
])
mitigated_model.fit(
    train_transf.features,
    train_transf.labels.ravel(),
    clf__sample_weight=train_transf.instance_weights  # MATCHES the step name 'clf'
)
pred_mitigated = mitigated_model.predict(test.features)

# Build prediction datasets
test_pred_orig = test.copy()
test_pred_orig.labels = pred_orig.reshape(-1, 1)
test_pred_mitigated = test.copy()
test_pred_mitigated.labels = pred_mitigated.reshape(-1, 1)

# Fairness metrics
orig_metric = ClassificationMetric(test, test_pred_orig, unprivileged_groups, privileged_groups)
mitigated_metric = ClassificationMetric(test, test_pred_mitigated, unprivileged_groups, privileged_groups)

# Report
results_for_plot = {
    "Disparate Impact": [orig_metric.disparate_impact(), mitigated_metric.disparate_impact()],
    "Equal Opportunity Difference": [orig_metric.equal_opportunity_difference(), mitigated_metric.equal_opportunity_difference()],
    "Accuracy": [accuracy_score(test.labels, pred_orig), accuracy_score(test.labels, pred_mitigated)],
}

# Prepare values for plotting
metric_names = list(results_for_plot.keys())
original_values = [v[0] for v in results_for_plot.values()]
reweighed_values = [v[1] for v in results_for_plot.values()]

x = range(len(metric_names))
bar_width = 0.35

# Create the bar chart
fig, ax = plt.subplots(figsize=(10, 6))
bar1 = ax.bar([i - bar_width/2 for i in x], original_values, bar_width, label='Original', color='steelblue')
bar2 = ax.bar([i + bar_width/2 for i in x], reweighed_values, bar_width, label='Reweighed', color='indianred')

# Chart details
ax.set_ylabel('Metric Value')
ax.set_title('Fairness and Accuracy Comparison: Original vs. Reweighed Model')
ax.set_xticks(x)
ax.set_xticklabels(metric_names)
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.7)

# Annotate each bar
for bars in [bar1, bar2]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom')

plt.tight_layout()
plt.show()