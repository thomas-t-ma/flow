import fcsparser
import pandas as pd
import numpy as np
import glob
import os
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Summary statistics method

def summarize_events(df):
    features = {}
    for col in df.columns:
        features[f"{col}_mean"] = df[col].mean()
        features[f"{col}_std"] = df[col].std()
        features[f"{col}_p25"] = np.percentile(df[col], 25)
        features[f"{col}_p75"] = np.percentile(df[col], 75)
    return features



# labels_df = pd.read_csv("working/labeled.csv")

# DJ config
labels_df = pd.read_csv("cleaned_data/text.csv")


print("number of negative: ", labels_df['label'].value_counts()[0])
print("number of positive: ", labels_df['label'].value_counts()[1])
print("number of ambiguous: ", labels_df['label'].value_counts()[2])


bad_rows = labels_df[~labels_df["label"].isin([0, 1])]
print("Dropped rows:\n", bad_rows)

labels_df = labels_df[labels_df["label"].isin([0, 1])]
labels_df["label"] = labels_df["label"].astype(int)




# Statistical

# X, y = [], []

# for _, row in labels_df.iterrows():
#     fcs_file = os.path.join("secure_fcs", row["id"] + ".fcs")
    
#     if not os.path.exists(fcs_file):
#         print(f"Warning: missing {fcs_file}, skipping")
#         continue

#     try:
#         meta, df = fcsparser.parse(fcs_file, reformat_meta=True)
#     except Exception as e:
#         print(f"Error reading {fcs_file}: {e}")
#         continue

#     features = summarize_events(df)
#     X.append(features)
#     y.append(row["label"])

# X = pd.DataFrame(X).fillna(0)
# y = np.array(y, dtype=int)

# print("Feature matrix shape:", X.shape)
# print("Labels:", np.bincount(y))

# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42, stratify=y
# )

# clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
# clf.fit(X_train, y_train)

# y_pred = clf.predict(X_test)

# print(classification_report(y_test, y_pred))




# Clustering

all_events = []
file_event_map = {}

# For testing, use a smaller subset of files
labels_df_small = labels_df.head(1)

for i, row in labels_df_small.iterrows():
    fcs_file = os.path.join("secure_fcs", row["id"] + ".fcs")
    print(fcs_file)
    try:
        meta, df = fcsparser.parse(fcs_file, reformat_meta=True)
    except Exception as e:
        print(f"Skipping {row['id']}: {e}")
        continue
    
    df_sample = df.sample(min(len(df), 5000), random_state=42)  
    all_events.append(df_sample.values)
    file_event_map[row["id"]] = df_sample

# Check
if len(all_events) == 0:
    raise ValueError("No FCS files were successfully parsed. Check file paths or parsing errors.")

all_events = np.vstack(all_events)

scaler = StandardScaler()
all_events_scaled = scaler.fit_transform(all_events)

k = 20
kmeans = KMeans(n_clusters=k, random_state=42)
kmeans.fit(all_events_scaled)

X, y = [], []

for _, row in labels_df.iterrows():
    fcs_file = os.path.join("secure_fcs", row["id"] + ".fcs")
    meta, df = fcsparser.parse(fcs_file, reformat_meta=True)

    df_scaled = scaler.transform(df.values)
    clusters = kmeans.predict(df_scaled)

    counts = np.bincount(clusters, minlength=k)
    proportions = counts / counts.sum()

    X.append(proportions)
    y.append(row["label"])

X = np.array(X)
y = np.array(y)

print("Feature matrix shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

clf = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42
)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred))




# Visualization

file_id = labels_df.iloc[0]["id"]        # or any ID you want
fcs_file = os.path.join("secure_fcs", file_id + ".fcs")

meta, df_single = fcsparser.parse(fcs_file, reformat_meta=True)
print(df.columns.tolist())

# --- scale and predict clusters ---
df_scaled = scaler.transform(df_single.values)
cluster_labels = kmeans.predict(df_scaled)

x_col = "FSC-A"      # replace with actual channel name from df_single.columns
y_col = "SSC-A"

plt.figure(figsize=(7,7))
palette = sns.color_palette("hsv", k)  # k = number of clusters you used
sns.scatterplot(
    x=df_single[x_col],
    y=df_single[y_col],
    hue=cluster_labels,
    palette=palette,
    s=2, alpha=0.4,
    legend=False
)
plt.xscale('log')
plt.yscale('log')

plt.xlabel(x_col)
plt.ylabel(y_col)
plt.title(f"Clusters for {file_id}")
plt.show()

print(df_single.columns)
# Kappa vs Lambda plot

plt.figure(figsize=(6,6))
sns.scatterplot(
    x=df_single["cKappa"], y=df_single["cLambda"], hue=cluster_labels, palette=palette,
    s=2, alpha=0.4
)
plt.xscale("log")
plt.yscale("log")
plt.xlabel("Kappa light chain")
plt.ylabel("Lambda light chain")
plt.title("Kappa vs Lambda")
plt.savefig(f"plots/{file_id}_kappa_lambda.png", dpi=300, bbox_inches='tight')
plt.show()

sns.scatterplot(x=df_single["CD45"], y=df_single["SSC-A"], hue=cluster_labels, palette=palette, s=2, alpha=0.4)
plt.xscale("log"); plt.yscale("log")
plt.xlabel("CD45")
plt.ylabel("SSC-A")
plt.title("CD45 vs SSC-A")
plt.savefig(f"plots/{file_id}_CD45_SSC-A.png", dpi=300, bbox_inches='tight')
plt.show()

sns.scatterplot(x=df_single["CD38 "], y=df_single["CD45"], hue=cluster_labels, palette=palette, s=2, alpha=0.4)
plt.xscale("log"); plt.yscale("log")
plt.xlabel("CD38")
plt.ylabel("CD45")
plt.title("CD38 vs CD45")
plt.savefig(f"plots/{file_id}_CD38_CD45.png", dpi=300, bbox_inches='tight')
plt.show()

sns.scatterplot(x=df_single["CD38 "], y=df_single["CD138"], hue=cluster_labels, palette=palette, s=2, alpha=0.4)
plt.xscale("log"); plt.yscale("log")
plt.xlabel("CD38")
plt.ylabel("CD138")
plt.title("CD38 vs CD138")
plt.savefig(f"plots/{file_id}_CD38_CD138.png", dpi=300, bbox_inches='tight')
plt.show()

sns.scatterplot(x=df_single["CD19"], y=df_single["CD56"], hue=cluster_labels, palette=palette, s=2, alpha=0.4)
plt.xscale("log"); plt.yscale("log")
plt.xlabel("CD19")
plt.ylabel("CD56")
plt.title("CD19 vs CD56")
plt.savefig(f"plots/{file_id}_CD19_CD56.png", dpi=300, bbox_inches='tight')
plt.show()

sns.histplot(df_single["CD19"], bins=200)
plt.xscale("log")
plt.show()

fig, axes = plt.subplots(2,2, figsize=(10,10))

# Deep Learning

