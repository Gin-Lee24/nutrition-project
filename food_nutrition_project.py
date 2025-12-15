# Food Nutrition Dataset Analysis (assignment-ready)
# Requirements:
# 1) groupby + 3+ stats methods
# 2) 2+ graphs (pandas/matplotlib)
# 3) 1+ ML method + evaluation metric

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = pd.read_csv("Food_Nutrition_Dataset.csv")

# Cleaning / basic checks
num_cols = ["calories","protein","carbs","fat","iron","vitamin_c"]
df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")
df = df.dropna(subset=num_cols + ["category","food_name"])

# 1) groupby + stats (3+ methods)
group_stats = (
    df.groupby("category")[num_cols]
      .agg(["mean","max","std","count"])
)
print("\n=== Grouped stats (top by avg calories) ===")
print(group_stats.sort_values(("calories","mean"), ascending=False).head(10))

# 2) Graphs (2+)
# Graph 1: Calorie scatter plot of ALL foods
plt.figure()
plt.scatter(range(len(df)), df["calories"])
plt.title("Calories of All Foods (Scatter Plot)")
plt.xlabel("Food Index")
plt.ylabel("Calories (kcal)")
plt.tight_layout()
plt.show()
plt.figure()
plt.scatter(df["protein"], df["fat"])
plt.title("Protein vs Fat (per 100g)")
plt.xlabel("Protein (g)")
plt.ylabel("Fat (g)")
plt.tight_layout()
plt.show()

# 3) ML: K-Means + silhouette score
features = ["calories","protein","carbs","fat","iron","vitamin_c"]
X = df[features].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

scores = {}
for k in [2,3,4,5,6]:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    scores[k] = silhouette_score(X_scaled, labels)
best_k = max(scores, key=scores.get)

print("\nSilhouette scores:", scores)
print("Best k:", best_k, "score:", scores[best_k])

kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(X_scaled)

print("\nCluster counts:")
print(df["cluster"].value_counts().sort_index())

centers = scaler.inverse_transform(kmeans.cluster_centers_)
centers_df = pd.DataFrame(centers, columns=features)
centers_df.index.name = "cluster"
print("\nCluster centers (original scale):")
print(centers_df)

# Optional: cluster-colored scatter
plt.figure()
for c in sorted(df["cluster"].unique()):
    sub = df[df["cluster"] == c]
    plt.scatter(sub["protein"], sub["fat"], label=f"cluster {c}")
plt.title("Protein vs Fat (colored by K-Means clusters)")
plt.xlabel("Protein (g)")
plt.ylabel("Fat (g)")
plt.legend()
plt.tight_layout()
plt.show()
