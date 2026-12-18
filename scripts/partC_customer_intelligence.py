import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.cleaning import iqr_fences
from src.features import load_splits
from src.paths import DATA, REPORTS, SEED
from src.recommender import RestaurantRecommender
from src.reporting import frame_table, write_report

BEHAVIOR = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]


def dunn_index(samples, labels, k):
    groups = [samples[labels == cluster] for cluster in range(k)]
    diameter = max(cdist(group, group).max() for group in groups)
    separation = min(cdist(group, other).min() for i, group in enumerate(groups) for other in groups[i+1:])
    return separation / diameter


def segments():
    customers = pd.read_csv(DATA / "customers.csv")
    values = StandardScaler().fit_transform(customers[BEHAVIOR])
    candidates = [KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(values) for k in range(2, 8)]
    metrics = pd.DataFrame([(m.n_clusters, m.inertia_, dunn_index(values, m.labels_, m.n_clusters)) for m in candidates],
                           columns=["K", "Within-cluster SS", "Dunn"])
    elbow = int(np.argmax(np.diff(metrics["Within-cluster SS"], n=2))) + 1
    chosen = candidates[elbow]
    profiles = customers.assign(segment=chosen.labels_).groupby("segment")[BEHAVIOR].mean()
    profiles.insert(0, "Customers", np.bincount(chosen.labels_))
    normalized = chosen.cluster_centers_
    business = {
        0: ("Routine buyers", "Test a repeat-order shortcut for familiar low-cost baskets."),
        1: ("Promotion regulars", "Offer a limited repeat-order voucher with a margin cap."),
        2: ("Late-night spenders", "Reserve late-night dispatch capacity near high-value restaurants."),
        3: ("High-value diners", "Offer premium restaurant discovery to high-spend customers."),
    }
    descriptors = [business[int(np.argmax([max(0, -center[0]), center[2], center[3], center[1]]))]
                   for center in normalized]
    profiles[["Profile", "Action"]] = descriptors
    pca = PCA().fit(values)
    ratio = pca.explained_variance_ratio_
    assert abs(ratio.sum() - 1) < 1e-6
    coordinates = pd.DataFrame(pca.transform(normalized)[:, :2], columns=["PC1", "PC2"]).rename_axis("segment")
    dunn = metrics.iloc[elbow].Dunn
    return chosen.n_clusters, [
        "## Segmentation",
        frame_table(metrics),
        f"K={chosen.n_clusters} is the strongest within-cluster sum-of-squares elbow. Its Dunn index is {dunn:.5f} "
        f"versus the maximum {metrics.Dunn.max():.5f}. Dunn depends on the closest cross-cluster pair and widest cluster, "
        "so use it as a check on separation alongside the reduction in within-cluster variation.",
        frame_table(profiles.reset_index()),
        "## PCA",
        frame_table(pd.DataFrame({"Component": np.arange(1, 5), "Variance ratio": ratio})),
        f"{np.searchsorted(np.cumsum(ratio), .95)+1} components keep at least 95% of the variance.",
        frame_table(coordinates.reset_index()),
        "The first two components can leave out behavioural differences, including how customers split time of day and promotions. "
        "PCA shows linear variance and cannot establish that a segment is stable or that a campaign will work.",
    ]


def anomaly_metrics(name, actual, flagged):
    return (name, int(flagged.sum()), int((actual & flagged).sum()), precision_score(actual, flagged, zero_division=0),
            recall_score(actual, flagged), f1_score(actual, flagged))


def anomalies():
    train, test = load_splits()
    clean = pd.concat([train, test], ignore_index=True)
    features = clean[["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]]
    design = features.fillna(features.median())
    value = design["order_value_inr"]
    truth = clean.order_id.isin(pd.read_csv(DATA / "anomaly_truth.csv").order_id)
    z = ((value - value.mean()) / value.std(ddof=0)).abs().gt(3)
    low, high = iqr_fences(value)
    iqr = ~value.between(low, high)
    forests = [(c, IsolationForest(contamination=c, random_state=SEED, n_jobs=2).fit_predict(design) == -1)
               for c in (.005, .01, .02)]
    rows = [anomaly_metrics(name, truth, flags) for name, flags in
            [("Absolute z > 3", z), ("IQR", iqr), ("Isolation forest (0.01)", forests[1][1])]]
    sensitivity = [anomaly_metrics(c, truth, flags) for c, flags in forests]
    headers = ["Method", "Flagged", "True positives", "Precision", "Recall", "F1"]
    winner = max(rows, key=lambda row: row[-1])
    return winner[0], [
        "## Basket anomalies",
        f"The combined clean population has {truth.sum()} known anomalies. Labels score the methods after the detectors have run.",
        frame_table(pd.DataFrame(rows, columns=headers)),
        frame_table(pd.DataFrame(sensitivity, columns=["Contamination", *headers[1:]])),
        f"Deploy **{winner[0]}** for review of baskets like these because it has the highest F1 ({winner[-1]:.3f}) "
        f"among the three candidates. Training basket value is strongly right-skewed ({train.order_value_inr.skew():.3f}). "
        "The z-score rule can give false alarms under strong skew or miss anomalies when many extreme values inflate the mean and standard deviation. "
        f"Here its precision is {rows[0][3]:.3f} and recall is {rows[0][4]:.3f}. The injected separation makes this benchmark easier than everyday abuse detection.",
    ]


def recommendations():
    ratings = pd.read_csv(DATA / "interactions.csv")
    training, test = train_test_split(ratings, test_size=.2, random_state=SEED)
    model = RestaurantRecommender().fit(training)
    predicted = [model.predict(u, i) for u, i in test[["user_id", "restaurant_id"]].itertuples(index=False, name=None)]
    baseline = root_mean_squared_error(test.rating, np.full(len(test), model.global_mean))
    score = root_mean_squared_error(test.rating, predicted)
    present_users, items = ratings.user_id.nunique(), ratings.restaurant_id.nunique()
    assert not ratings.duplicated(["user_id", "restaurant_id"]).any()
    sparsity = 1 - len(ratings) / (3000 * items)
    full = RestaurantRecommender().fit(ratings)
    lists = [(u, i, restaurant, estimate) for u in (1, 2, 3)
             for i, (restaurant, estimate) in enumerate(full.recommend(u), 1)]
    for u, _, i, _ in lists:
        assert not ((ratings.user_id == u) & (ratings.restaurant_id == i)).any()
    return score, [
        "## Item-based recommendations",
        f"The 3,000-user by {items}-restaurant panel has {len(ratings):,} ratings, {present_users:,} users with a rating "
        f"and {sparsity:.2%} sparsity. Panel user IDs are independent of customer IDs.",
        f"On the 20% rating holdout, global mean RMSE is **{baseline:.5f}** and item-based RMSE is **{score:.5f}**. "
        + ("The personalised fit improves on the mean. " if score < baseline else "The mean has the lower error. ")
        + "High sparsity limits co-ratings, so the user-average fallback matters.",
        "The predictor uses up to 10 positively similar rated restaurants, ranked by mean-centred item cosine, "
        "with smaller restaurant IDs breaking ties. It adds the similarity-weighted mean residual to the user's mean. "
        "Without positive neighbours it uses the user's mean, or the global training mean for an unseen user.",
        "The lists below refit on all ratings, exclude restaurants already rated and sort by score rounded to six decimals, then restaurant ID.",
        frame_table(pd.DataFrame(lists, columns=["User", "Rank", "Restaurant", "Predicted rating"]).assign(
            **{"Predicted rating": [f"{estimate:.6f}" for _, _, _, estimate in lists]})),
    ]


def main():
    k, segmentation = segments()
    anomaly, detection = anomalies()
    rmse, recommender = recommendations()
    write_report(REPORTS / "partC_customer_intelligence.md", "# Customer intelligence",
                 *segmentation, *detection, *recommender)
    print(f"Customer segments K={k}. Basket detector {anomaly}. Item-based RMSE {rmse:.5f}.")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
