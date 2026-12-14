import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("customer_clusters_visualized.csv")

print("Loaded dataset shape:", data.shape)
print("\nFirst five customers:")
print(data.head())

features = [
    "Age",
    "Annual_Income",
    "Spending_Score"
]

print("\nSelected features:", features)


required_columns = features + ["Cluster"]

for column in required_columns:
    if column not in data.columns:
        raise ValueError(f"Missing required column: {column}")


pair_plot = sns.pairplot(
    data[features + ["Cluster"]],
    vars=features,
    hue="Cluster",
    palette="Set2",
    diag_kind="hist"
)

pair_plot.fig.suptitle(
    "Multi-Feature Customer Cluster Pair Plot",
    y=1.02
)

pair_plot.savefig(
    "multi_feature_pair_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


plt.figure(figsize=(9, 6))

bubble_sizes = data["Age"] * 8

scatter = plt.scatter(
    data["Annual_Income"],
    data["Spending_Score"],
    s=bubble_sizes,
    c=data["Cluster"],
    cmap="viridis",
    alpha=0.65,
    edgecolor="black",
    linewidth=0.4
)

plt.title("Customer Bubble Chart")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.colorbar(scatter, label="Cluster")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("multi_feature_bubble_chart.png", dpi=300)
plt.show()


fig, axes = plt.subplots(1, 3, figsize=(17, 5))

for axis, feature in zip(axes, features):
    sns.histplot(
        data=data,
        x=feature,
        hue="Cluster",
        bins=15,
        kde=True,
        palette="Set2",
        alpha=0.45,
        ax=axis
    )

    axis.set_title(f"{feature} Distribution by Cluster")
    axis.set_xlabel(feature)
    axis.set_ylabel("Number of Customers")

plt.tight_layout()
plt.savefig("multi_feature_histograms.png", dpi=300)
plt.show()


cluster_means = data.groupby("Cluster")[features].mean().round(2)

print("\nAverage feature values by cluster:")
print(cluster_means)

cluster_means.to_csv("multi_feature_cluster_means.csv")

cluster_means.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Average Feature Comparison by Cluster")
plt.xlabel("Cluster")
plt.ylabel("Average Value")
plt.xticks(rotation=0)
plt.legend(title="Feature")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("multi_feature_cluster_comparison.png", dpi=300)
plt.show()


plt.figure(figsize=(7, 5))

correlation = data[features].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("multi_feature_correlation_heatmap.png", dpi=300)
plt.show()


largest_income_difference = (
    cluster_means["Annual_Income"].max()
    - cluster_means["Annual_Income"].min()
)

largest_spending_difference = (
    cluster_means["Spending_Score"].max()
    - cluster_means["Spending_Score"].min()
)

highest_spending_cluster = cluster_means[
    "Spending_Score"
].idxmax()

lowest_spending_cluster = cluster_means[
    "Spending_Score"
].idxmin()

youngest_cluster = cluster_means["Age"].idxmin()
oldest_cluster = cluster_means["Age"].idxmax()

observations = [
    f"Annual income separates the clusters with an average difference of {largest_income_difference:.2f}.",
    f"Spending score separates the clusters with an average difference of {largest_spending_difference:.2f}.",
    f"Cluster {highest_spending_cluster} has the highest average spending score.",
    f"Cluster {lowest_spending_cluster} has the lowest average spending score.",
    f"Cluster {youngest_cluster} has the youngest average customer age.",
    f"Cluster {oldest_cluster} has the oldest average customer age.",
    "Income and spending score appear to be the clearest features for customer segmentation.",
    "Age provides additional customer information, but it may not separate the groups as clearly as income and spending."
]

print("\nMulti-feature observations:")

for number, observation in enumerate(observations, start=1):
    print(f"{number}. {observation}")


with open("multi_feature_analysis_report.txt", "w") as report:
    report.write("Multi-Feature Customer Cluster Analysis\n")
    report.write("=" * 45 + "\n\n")

    report.write("Selected features:\n")
    for feature in features:
        report.write(f"- {feature}\n")

    report.write("\nCluster average table:\n")
    report.write(cluster_means.to_string())

    report.write("\n\nObservations:\n")

    for number, observation in enumerate(observations, start=1):
        report.write(f"{number}. {observation}\n")

    report.write(
        "\nLimitation:\n"
        "The dataset contains Age, Annual Income and Spending Score only. "
        "Purchase Frequency and Average Order Value were not available, "
        "so customer behaviour may not be fully represented.\n"
    )

print("\nSaved files:")
print("- multi_feature_pair_plot.png")
print("- multi_feature_bubble_chart.png")
print("- multi_feature_histograms.png")
print("- multi_feature_cluster_comparison.png")
print("- multi_feature_correlation_heatmap.png")
print("- multi_feature_cluster_means.csv")
print("- multi_feature_analysis_report.txt")