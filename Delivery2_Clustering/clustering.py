"""Imputation, clustering and chart helpers for the ACDC clustering notebook (Group 55)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import RegularPolygon
from minisom import MiniSom
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans, MeanShift, estimate_bandwidth
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# Project colours of Delivery 1: the notebook adds the Delivery1_EDA folder to the path before importing this file
from charts import ACTIVE_COLOR, ENDED_COLOR, HIGHLIGHT_COLOR, MAIN_COLOR, TIER_COLORS


# Seed of every step with a random part
RANDOM_SEED = 42

# KNN imputation: number of similar members used, and the skewed variables put on a log scale first
K_NEIGHBOURS = 5
SKEWED_FEATURES = ["tenure_days", "total_visits", "days_since_last_visit", "meeting_room_hours", "event_space_hours",
                   "guest_passes_issued", "lifetime_value"]

# Training iterations of every SOM: a little over 3 passes over the 14,745 members
SOM_ITERATIONS = 50000

# One colour per cluster, the same as the dendrogram branches in 4.1.3
CLUSTER_COLORS = [MAIN_COLOR, ACTIVE_COLOR, TIER_COLORS["flex"], ENDED_COLOR]

# Folder for the animations: every GIF is saved here, with a PNG of its last frame for the PDF report
ANIMATION_PATH = Path("figures/animations")


# ---------------------------------------------------------------- Imputation (2.4)

def global_median_estimate(df, target, related=None, rows=None):
    """Estimate `target` for every member as the median of all members (of the group in `rows`, if given).

    `related` is not used: it is there so the method can be called like the others.
    """
    data = df if rows is None else df[rows]
    return pd.Series(data[target].median(), index=data.index)


def median_estimate(df, target, related=None, rows=None):
    """Estimate `target` for every member as the median of their plan (or of everyone, if the plan is unknown).

    `related` is not used: it is there so all the methods can be called in the same way.
    """
    data = df if rows is None else df[rows]
    return data.groupby("plan_tier")[target].transform("median").fillna(data[target].median())


def knn_estimate(df, target, related, rows=None, k=K_NEIGHBOURS):
    """Estimate `target` for every member as the mean of the k most similar members.

    Similarity is measured on the plan and the `related` columns (skewed ones on a log scale, all standardised).
    `rows` limits the neighbours to a group, for example the users of a service.
    """
    data = df if rows is None else df[rows]
    plans = pd.get_dummies(data["plan_tier"], dtype=float)
    plans.loc[data["plan_tier"].isna()] = np.nan          # unknown plan: left out of the distance
    X = pd.concat([data[[target] + related].astype(float), plans], axis=1)

    log_columns = [c for c in [target] + related if c in SKEWED_FEATURES]
    X[log_columns] = np.log1p(X[log_columns])

    scaler = StandardScaler()
    filled = scaler.inverse_transform(KNNImputer(n_neighbors=k).fit_transform(scaler.fit_transform(X)))
    estimate = pd.Series(filled[:, 0], index=data.index)
    return np.expm1(estimate) if target in SKEWED_FEATURES else estimate


def knn_donor(df, target, related, rows=None, k=K_NEIGHBOURS, seed=RANDOM_SEED):
    """For each member with a missing `target`, copy the value of one of their k most similar members, chosen at random.

    Similarity is measured as in knn_estimate. Copying a real value keeps the spread of the data, while the average
    pulls every estimate towards the middle.
    """
    data = df if rows is None else df[rows]
    plans = pd.get_dummies(data["plan_tier"], dtype=float)
    X = pd.concat([data[related].astype(float), plans], axis=1)
    log_columns = [c for c in related if c in SKEWED_FEATURES]
    X[log_columns] = np.log1p(X[log_columns])
    X = StandardScaler().fit_transform(X.fillna(X.median()))

    known = data[target].notna().to_numpy()
    neighbours = NearestNeighbors(n_neighbors=k).fit(X[known]).kneighbors(X[~known], return_distance=False)
    chosen = neighbours[np.arange(len(neighbours)), np.random.default_rng(seed).integers(0, k, len(neighbours))]
    return pd.Series(data.loc[known, target].to_numpy()[chosen], index=data.index[~known])


def regression_estimate(df, target, related, rows=None):
    """Estimate `target` for every member with a linear regression on the plan and the `related` columns.

    Skewed columns (tenure_days among them) are put on a log scale, and missing inputs get the median.
    lifetime_value is modelled on a log scale too, so the model is close to
    log(value) = log(price of the plan) + log(months), and the prediction is turned back into euros.
    """
    data = df if rows is None else df[rows]
    plans = pd.get_dummies(data["plan_tier"], dtype=float)
    X = data[related].astype(float)
    log_columns = [c for c in related if c in SKEWED_FEATURES]
    X[log_columns] = np.log1p(X[log_columns])
    X = pd.concat([X.fillna(X.median()), plans], axis=1)

    log_target = target == "lifetime_value"
    y = np.log1p(data[target]) if log_target else data[target]
    known = y.notna()
    prediction = LinearRegression().fit(X[known], y[known]).predict(X)
    estimate = pd.Series(prediction, index=data.index)
    estimate = np.expm1(estimate) if log_target else estimate
    return estimate.clip(lower=0)          # no variable can be negative


# ---------------------------------------------------------------- Quality of the clusters

def total_sum_of_squares(X):
    """Sum of the squared distances of every member to the overall mean (the total variance, not divided by n)."""
    X = np.asarray(X)
    return ((X - X.mean(axis=0)) ** 2).sum()


def r_squared(X, labels):
    """Share of the total sum of squares explained by the clusters: between-cluster SS / total SS.

    The between-cluster SS is the total SS minus the within-cluster SS (each member against its own cluster mean).
    1 means the clusters explain all the variance, 0 means they explain nothing.
    """
    X, labels = np.asarray(X), np.asarray(labels)
    within = sum(total_sum_of_squares(X[labels == cluster]) for cluster in np.unique(labels))
    return 1 - within / total_sum_of_squares(X)


def silhouette_plot(X, labels, names, title):
    """Silhouette of every member, sorted inside its cluster, with the average and the negative values per cluster.

    The silhouette compares every pair of members, so it is computed on a random sample of 5,000 members with
    random_state=RANDOM_SEED, the same sample that silhouette_score uses in 4.1.2 (sample_size=5000).
    """
    sample = X.assign(cluster=labels).sample(5000, random_state=RANDOM_SEED)
    sample_labels = sample.pop("cluster")
    values = pd.Series(silhouette_samples(sample, sample_labels), index=sample.index)

    # One block per cluster: a horizontal bar per member, from the lowest to the highest silhouette
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    gap, start, centres = 60, 0, []
    for cluster in names:
        block = np.sort(values[sample_labels == cluster])
        ax.barh(np.arange(start, start + len(block)), block, height=1, color=CLUSTER_COLORS[cluster], linewidth=0)
        centres.append(start + len(block) / 2)
        start += len(block) + gap
    ax.axvline(values.mean(), color="black", linestyle="--")
    ax.set_yticks(centres, [f"{cluster} {name}" for cluster, name in names.items()])
    ax.set_ylim(start, -gap)   # cluster 0 at the top
    ax.grid(False, axis="y")
    ax.set_xlabel("Silhouette (sample of 5,000 members)")
    ax.set_title(f"{title}\nAverage silhouette {values.mean():.3f} (dashed line)", fontsize=13)
    plt.show()

    # Average silhouette and share of members with a negative silhouette (closer to another cluster than to their own)
    groups = values.groupby(sample_labels)
    table = pd.DataFrame({"Members in the sample": groups.size(), "Average silhouette": groups.mean().round(3),
                          "Negative silhouette (%)": groups.apply(lambda s: (s < 0).mean() * 100).round(1)})
    print(table.rename(index=names).rename_axis("Cluster").to_string())
    print(f"\nAll clusters: average silhouette {values.mean():.3f}, negative silhouette {(values < 0).mean() * 100:.1f}%")


def comparison_table(X, labels_dict, reference, sample_index):
    """One row per method: clusters, smallest cluster (%), R², silhouette and adjusted Rand index against `reference`.

    Every entry of `labels_dict` is a Series of cluster labels indexed by member. R² and the ARI use the members that the
    Series covers (all the members of the fit, or only the sample for ward), the silhouette uses the members of
    `sample_index`. Noise (-1) is not counted as a cluster, but it is its own group in the R² and the silhouette.
    """
    rows = {}
    for method, labels in labels_dict.items():
        sizes = labels[labels >= 0].value_counts()
        on_sample = labels.loc[sample_index.intersection(labels.index)]
        rows[method] = {
            "Clusters": len(sizes),
            "Smallest cluster (%)": sizes.min() / len(labels) * 100,
            "R²": r_squared(X.loc[labels.index], labels),
            "Silhouette (sample)": silhouette_score(X.loc[on_sample.index], on_sample),
            "ARI against K-Means": adjusted_rand_score(reference.loc[labels.index], labels),
        }
    return pd.DataFrame(rows).T


def seed_agreement(partitions):
    """Lowest and mean adjusted Rand index between every pair of partitions."""
    pairs = [adjusted_rand_score(partitions[a], partitions[b]) for a in range(len(partitions)) for b in range(a)]
    return {"Lowest ARI": min(pairs), "Mean ARI": np.mean(pairs)}


# ---------------------------------------------------------------- Self-Organizing Map

def som_grid_test(X, sizes, sigmas, iterations=SOM_ITERATIONS):
    """Train one square hexagonal SOM per grid size and neighbourhood width (sigma) on the scaled data X.

    Returns the trained maps (by (size, sigma)) and a table with the quantization error (mean distance of each member to
    its best matching unit) and the topographic error (share of members whose two closest units are not neighbours),
    before and after training, plus the number of units that no member falls into.
    """
    X = np.asarray(X)
    soms, rows = {}, []
    for size in sizes:
        for sigma in sigmas:
            som = MiniSom(size, size, X.shape[1], sigma=sigma, learning_rate=0.5, neighborhood_function="gaussian",
                          topology="hexagonal", random_seed=RANDOM_SEED)
            som.random_weights_init(X)
            before = som.quantization_error(X), som.topographic_error(X)
            som.train_batch(X, iterations)
            soms[(size, sigma)] = som
            rows.append({"Grid": f"{size}x{size}", "Sigma": sigma,
                         "Quantization error, before": before[0], "Quantization error, after": som.quantization_error(X),
                         "Topographic error, before": before[1], "Topographic error, after": som.topographic_error(X),
                         "Empty units": int((som.activation_response(X) == 0).sum())})
    return soms, pd.DataFrame(rows).set_index(["Grid", "Sigma"])


def plot_hexagons(matrix, som, ax, title, cmap, annot=None, colorbar_label=None, vmin=None, vmax=None):
    """Draw one value per unit (a grid x grid matrix) on the hexagonal grid of a trained `som`, on the axes `ax`.

    `annot` is an optional matrix of the same shape with a text for each unit (for example its cluster).
    A colour bar is added only when `colorbar_label` is given.
    """
    matrix = np.asarray(matrix, dtype=float)
    norm = plt.Normalize(matrix.min() if vmin is None else vmin, matrix.max() if vmax is None else vmax)
    xx, yy = som.get_euclidean_coordinates()
    for (i, j), value in np.ndenumerate(matrix):
        # Odd rows are shifted by half a unit, and rows are sqrt(3)/2 apart, so the hexagons fit together
        centre = (xx[i, j], yy[i, j] * np.sqrt(3) / 2)
        ax.add_patch(RegularPolygon(centre, numVertices=6, radius=1 / np.sqrt(3), facecolor=cmap(norm(value)),
                                    edgecolor="white", linewidth=0.4))
        if annot is not None:
            ax.text(*centre, annot[i][j], ha="center", va="center", fontsize=7)
    ax.set_xlim(xx.min() - 1, xx.max() + 1)
    ax.set_ylim(yy.min() * np.sqrt(3) / 2 - 1, yy.max() * np.sqrt(3) / 2 + 1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=13)
    if colorbar_label is not None:
        ax.figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.8, label=colorbar_label)


def som_unit_r2(som, k_range, title):
    """Cluster the unit weights of `som` (not the members) with K-Means and ward for every k, plot the R² on the units
    and return it as a table."""
    units = som.get_weights().reshape(-1, som.get_weights().shape[-1])
    table = pd.DataFrame({
        "K-Means": {k: r_squared(units, KMeans(n_clusters=k, n_init=20, random_state=RANDOM_SEED).fit_predict(units))
                    for k in k_range},
        "ward": {k: r_squared(units, AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(units))
                 for k in k_range},
    })
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for method, color in [("K-Means", HIGHLIGHT_COLOR), ("ward", ACTIVE_COLOR)]:
        ax.plot(table.index, table[method], marker="o", color=color, label=f"SOM + {method}")
    ax.set_xticks(list(k_range))
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("R² on the units")
    ax.set_title(title, fontsize=13)
    ax.legend(frameon=False)
    plt.show()
    return table


def som_member_labels(som, X, unit_labels):
    """Cluster of every member of X: the cluster of its best matching unit (`unit_labels` is a grid x grid matrix)."""
    return np.array([unit_labels[som.winner(x)] for x in np.asarray(X)])


def som_kmeans_labels(X, k, size, sigma, seed):
    """SOM + K-Means as in 4.1.4 and 4.2.4, with another seed."""
    som = MiniSom(size, size, X.shape[1], sigma=sigma, learning_rate=0.5, neighborhood_function="gaussian",
                  topology="hexagonal", random_seed=seed)
    som.random_weights_init(X.to_numpy())
    som.train_batch(X.to_numpy(), SOM_ITERATIONS)
    units = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(som.get_weights().reshape(-1, X.shape[1]))
    return som_member_labels(som, X, units.reshape(size, size))


# ---------------------------------------------------------------- Gaussian Mixture

def gmm_selection(X, n_range, title, covariance_types=("full", "tied", "diag", "spherical")):
    """Fit a Gaussian Mixture (10 starts) for every number of components and covariance type on X.

    Plots AIC and BIC of the full covariance (left) and the BIC of every covariance type (right), and returns all the
    scores in a table. Lower is better for both: they reward the fit and penalise the number of parameters.
    """
    rows = []
    for covariance in covariance_types:
        for n in n_range:
            gmm = GaussianMixture(n_components=n, covariance_type=covariance, n_init=10, random_state=RANDOM_SEED).fit(X)
            rows.append({"Covariance": covariance, "Components": n, "AIC": gmm.aic(X), "BIC": gmm.bic(X)})
    scores = pd.DataFrame(rows)

    full = scores[scores["Covariance"] == "full"].set_index("Components")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
    axes[0].plot(full.index, full["AIC"], marker="o", color=MAIN_COLOR, label="AIC")
    axes[0].plot(full.index, full["BIC"], marker="o", color=HIGHLIGHT_COLOR, label="BIC")
    axes[0].set_title("AIC and BIC, full covariance", fontsize=13)
    type_colors = {"full": HIGHLIGHT_COLOR, "tied": MAIN_COLOR, "diag": ACTIVE_COLOR, "spherical": ENDED_COLOR}
    for covariance, values in scores.groupby("Covariance"):
        axes[1].plot(values["Components"], values["BIC"], marker="o", color=type_colors[covariance], label=covariance)
    axes[1].set_title("BIC by covariance type", fontsize=13)
    for ax in axes:
        ax.set_xticks(list(n_range))
        ax.set_xlabel("Number of components")
        ax.set_ylabel("Score (lower is better)")
        ax.legend(frameon=False)
    fig.suptitle(title, fontsize=15)
    plt.show()
    return scores


def plot_max_probability(proba, title, threshold=0.7):
    """Histogram of the highest membership probability of each member, with a line at `threshold`.
    Returns the share of members below it (members the model cannot place clearly in one component)."""
    highest = np.asarray(proba).max(axis=1)
    uncertain = (highest < threshold).mean()
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    ax.hist(highest, bins=30, color=MAIN_COLOR, edgecolor="black")
    ax.axvline(threshold, color=HIGHLIGHT_COLOR, linestyle="--", linewidth=1.5,
               label=f"{threshold} ({uncertain:.1%} of the members below)")
    ax.set_yscale("log")
    ax.set_xlabel("Highest probability of the member")
    ax.set_ylabel("Members (log scale)")
    ax.set_title(title, fontsize=13)
    ax.legend(frameon=False)
    plt.show()
    return uncertain


# ---------------------------------------------------------------- DBSCAN and Mean Shift

def k_distance_plot(X, min_samples, eps, title):
    """Sorted distance of every member to its min_samples-th nearest neighbour (the member itself counts, as in DBSCAN),
    with a dashed line at the chosen `eps`. The left panel shows all members, the right one the last 5%."""
    distances = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)[0][:, -1]
    distances = np.sort(distances)
    last = int(len(distances) * 0.95)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
    axes[0].plot(distances, color=ACTIVE_COLOR)
    axes[1].plot(np.arange(last, len(distances)), distances[last:], color=ACTIVE_COLOR)
    for ax in axes:
        ax.axhline(eps, color=HIGHLIGHT_COLOR, linestyle="--", linewidth=1.5, label=f"eps = {eps}")
        ax.set_xlabel("Members, sorted by distance")
        ax.set_ylabel(f"Distance to neighbour {min_samples}")
    axes[0].set_title("All members", fontsize=13)
    axes[1].set_title("Last 5% of the members", fontsize=13)
    axes[0].legend(frameon=False)
    fig.suptitle(title, fontsize=15)
    plt.show()


def dbscan_eps_test(X, min_samples, eps_values):
    """Number of clusters, share of noise and size of the largest cluster for a few values of eps around the elbow."""
    rows = []
    for eps in eps_values:
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
        clustered = labels[labels >= 0]
        rows.append({"eps": eps, "Clusters": len(np.unique(clustered)), "Noise (%)": (labels == -1).mean() * 100,
                     "Largest cluster (%)": np.bincount(clustered).max() / len(labels) * 100})
    return pd.DataFrame(rows).set_index("eps")


def meanshift_test(X, sample, quantiles, title):
    """Estimate the bandwidth on `sample` for each quantile, fit Mean Shift on X with it, and return a table with the
    number of clusters, the largest and the smallest cluster (% of the members) and the R². Also plots the table."""
    rows = []
    for quantile in quantiles:
        bandwidth = estimate_bandwidth(sample, quantile=quantile, random_state=RANDOM_SEED)
        labels = MeanShift(bandwidth=bandwidth, bin_seeding=True, n_jobs=-1).fit_predict(X)
        sizes = np.bincount(labels) / len(labels) * 100
        rows.append({"Quantile": quantile, "Bandwidth": bandwidth, "Clusters": len(sizes),
                     "Largest cluster (%)": sizes.max(), "Smallest cluster (%)": sizes.min(), "R²": r_squared(X, labels)})
    table = pd.DataFrame(rows).set_index("Quantile")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4), layout="constrained")
    for ax, column in zip(axes, ["Clusters", "Largest cluster (%)", "R²"]):
        ax.bar([str(q) for q in table.index], table[column], color=MAIN_COLOR, edgecolor="black")
        for position, value in enumerate(table[column]):
            ax.text(position, value, f"{value:.0f}" if column == "Clusters" else f"{value:.2f}", ha="center", va="bottom")
        ax.set_xlabel("Quantile used for the bandwidth")
        ax.set_title(column, fontsize=13)
    fig.suptitle(title, fontsize=15)
    plt.show()
    return table


# ---------------------------------------------------------------- Evaluation of the segments

def closest_members(X, k=15):
    """Positions of the k closest members of every member."""
    return NearestNeighbors(n_neighbors=k).fit(X).kneighbors(return_distance=False)


def effect_label(value, thresholds):
    """Size of an effect from the usual (small, medium, large) thresholds."""
    small, medium, large = thresholds
    return "large" if value >= large else "medium" if value >= medium else "small" if value >= small else "negligible"


# ---------------------------------------------------------------- Animations

def save_animation(fig, draw_frame, frames, name, fps):
    """Saves the frames as a GIF and the last frame as a PNG, closes the figure and shows the GIF."""
    gif_path = ANIMATION_PATH / f"{name}.gif"
    FuncAnimation(fig, draw_frame, frames=frames).save(gif_path, writer=PillowWriter(fps=fps), dpi=80)
    # The PDF report cannot show animations, so the last frame is also kept as a still image
    draw_frame(frames[-1])
    fig.savefig(gif_path.with_suffix(".png"), dpi=150)
    plt.close(fig)   # otherwise the static figure would be shown a second time below the GIF
    display(Image(filename=str(gif_path)))
    print(f"Saved {gif_path} ({gif_path.stat().st_size / 1e6:.2f} MB) and {gif_path.with_suffix('.png').name}")
