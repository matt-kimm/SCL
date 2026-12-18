"""Window extraction, cube-level clustering/classification and SEG-Y export."""

from pathlib import Path
import numpy as np


def _model(method: str, n_clusters: int, seed=42):
    sklearn_cluster = __import__("sklearn.cluster", fromlist=["KMeans", "MiniBatchKMeans", "DBSCAN", "AgglomerativeClustering"])
    mixture = __import__("sklearn.mixture", fromlist=["GaussianMixture"]).GaussianMixture
    if method == "kmeans":
        return sklearn_cluster.KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    if method == "minibatch":
        return sklearn_cluster.MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, batch_size=4096, n_init=5)
    if method == "dbscan":
        return sklearn_cluster.DBSCAN(eps=0.5, min_samples=5)
    if method == "agglomerative":
        return sklearn_cluster.AgglomerativeClustering(n_clusters=n_clusters)
    if method == "gmm":
        return mixture(n_components=n_clusters, random_state=seed, covariance_type="diag", reg_covar=1e-5)
    if method == "ensemble":
        return sklearn_cluster.KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    raise ValueError(f"Неизвестный метод кластеризации: {method}")


def _classifier(method: str):
    linear = __import__("sklearn.linear_model", fromlist=["LogisticRegression"]).LogisticRegression
    ens = __import__("sklearn.ensemble", fromlist=["RandomForestClassifier"])
    svm = __import__("sklearn.svm", fromlist=["SVC"]).SVC
    if method == "logistic":
        return linear(max_iter=1000, class_weight="balanced")
    if method == "rf":
        return ens.RandomForestClassifier(n_estimators=100, max_depth=12, class_weight="balanced", n_jobs=-1, random_state=42)
    if method == "gb":
        hist = __import__("sklearn.ensemble", fromlist=["HistGradientBoostingClassifier"]).HistGradientBoostingClassifier
        return hist(max_iter=100, learning_rate=0.1, max_depth=6, random_state=42)
    if method == "svm":
        return svm(probability=True, class_weight="balanced", cache_size=1000, random_state=42)
    if method == "ensemble":
        from sklearn.ensemble import VotingClassifier
        return VotingClassifier(estimators=[("lr", linear(max_iter=1000, class_weight="balanced")),
            ("rf", ens.RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced", n_jobs=-1, random_state=42)),
            ("gb", __import__("sklearn.ensemble", fromlist=["HistGradientBoostingClassifier"]).HistGradientBoostingClassifier(
                max_iter=100, random_state=42))], voting="soft", n_jobs=-1)
    raise ValueError(f"Неизвестный алгоритм классификации: {method}")


def _ensemble_labels(features: np.ndarray, n_clusters: int) -> np.ndarray:
    """Align four clustering partitions on a bounded sample, vote, then propagate labels."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.neighbors import KNeighborsClassifier

    sample_size = min(5000, len(features))
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(features), sample_size, replace=False)
    sample = features[sample_idx]
    partitions = []
    for method in ("kmeans", "minibatch", "gmm", "agglomerative"):
        if method == "agglomerative" and sample_size > 3000:
            local_idx = rng.choice(sample_size, 3000, replace=False)
            base_labels = _model(method, n_clusters).fit_predict(sample[local_idx])
            propagator = KNeighborsClassifier(n_neighbors=5, weights="distance")
            propagator.fit(sample[local_idx], base_labels)
            labels = propagator.predict(sample)
        else:
            labels = _model(method, n_clusters).fit_predict(sample)
        partitions.append(labels)

    reference = partitions[0]
    aligned = [reference]
    for labels in partitions[1:]:
        overlap = np.zeros((n_clusters, n_clusters), dtype=np.int64)
        np.add.at(overlap, (labels.astype(int), reference.astype(int)), 1)
        rows, cols = linear_sum_assignment(-overlap)
        remap = np.zeros(n_clusters, dtype=np.int32)
        remap[rows] = cols
        aligned.append(remap[labels.astype(int)])
    votes = np.zeros((sample_size, n_clusters), dtype=np.int16)
    for labels in aligned:
        np.add.at(votes, (np.arange(sample_size), labels), 1)
    sample_labels = votes.argmax(axis=1)
    if len(features) == sample_size:
        return sample_labels
    propagator = KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1)
    propagator.fit(sample, sample_labels)
    return propagator.predict(features)


def analyze_cube(data, etalons: dict, settings: dict, output_dir: str) -> dict:
    """Analyze valid top-to-bottom windows and export full and trimmed SEG-Y volumes."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

    dt = float(settings["dt_ms"])
    win_len = int(etalons["window_len"])
    if win_len < 2:
        raise ValueError("Окно эталона слишком короткое")
    cube = data.cube
    if abs(dt - data.dt_ms) > 1e-6:
        scipy_interp = __import__("scipy.interpolate", fromlist=["interp1d"])
        old_t = data.start_ms + np.arange(cube.shape[1]) * data.dt_ms
        new_t = np.arange(old_t[0], old_t[-1] + dt / 2, dt)
        cube = scipy_interp.interp1d(old_t, cube, axis=1, bounds_error=False, fill_value=0)(new_t).astype(np.float32)
        top_idx = np.clip(np.searchsorted(new_t, data.top_ms, side="left"), 0, cube.shape[1] - 1)
        bottom_idx = np.clip(np.searchsorted(new_t, data.bottom_ms, side="right") - 1, 0, cube.shape[1] - 1)
        cube_start = old_t[0]
    else:
        time_axis = data.start_ms + np.arange(cube.shape[1]) * dt
        top_idx = np.clip(np.searchsorted(time_axis, data.top_ms, side="left"), 0, cube.shape[1] - 1)
        bottom_idx = np.clip(np.searchsorted(time_axis, data.bottom_ms, side="right") - 1, 0, cube.shape[1] - 1)
        cube_start = data.start_ms
    trace_ids, starts = [], []
    for trace_i, (top, bottom) in enumerate(zip(top_idx, bottom_idx)):
        last = min(int(bottom) - win_len + 1, cube.shape[1] - win_len)
        if last >= top:
            trace_ids.extend([trace_i] * (last - int(top) + 1))
            starts.extend(range(int(top), last + 1))
    trace_ids = np.asarray(trace_ids, dtype=np.int32)
    starts = np.asarray(starts, dtype=np.int32)
    if not len(starts):
        raise ValueError("Нет валидных окон внутри кровли и подошвы; проверьте время поверхностей и длину эталона")
    offsets = np.arange(win_len)[None, :]
    raw = cube[trace_ids[:, None], starts[:, None] + offsets]
    normalized_cube = (cube - cube.mean(axis=1, keepdims=True)) / (cube.std(axis=1, keepdims=True) + 1e-12)
    envelope_cube = np.abs(__import__("scipy.signal", fromlist=["hilbert"]).hilbert(cube, axis=1))
    normalized_envelope = (envelope_cube - envelope_cube.mean(axis=1, keepdims=True)) / (
        envelope_cube.std(axis=1, keepdims=True) + 1e-12
    )
    sig = normalized_cube[trace_ids[:, None], starts[:, None] + offsets].astype(np.float32)
    env = normalized_envelope[trace_ids[:, None], starts[:, None] + offsets].astype(np.float32)
    ref = etalons["waves"].astype(np.float32)
    ref_env = etalons["envelopes"].astype(np.float32)
    corr = (sig @ ref.T) / (np.linalg.norm(sig, axis=1)[:, None] * np.linalg.norm(ref, axis=1)[None, :] + 1e-12)
    env_corr = (env @ ref_env.T) / (np.linalg.norm(env, axis=1)[:, None] * np.linalg.norm(ref_env, axis=1)[None, :] + 1e-12)
    corr_all, env_corr_all = corr.max(axis=1), env_corr.max(axis=1)
    if settings["analysis_type"] == "classification":
        y = (corr_all >= float(settings["corr_threshold"])).astype(int)
        if np.unique(y).size < 2:
            raise ValueError("Порог корреляции разметил все окна одним классом; измените порог")
        x = np.hstack((sig, env))
        scaler = StandardScaler()
        x = scaler.fit_transform(x)
        model = _classifier(settings["classification_method"])
        metrics = {}
        if settings.get("use_cv") and len(np.unique(trace_ids)) >= 5:
            try:
                from sklearn.model_selection import StratifiedGroupKFold
                splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
            except ImportError:
                from sklearn.model_selection import GroupKFold
                splitter = GroupKFold(n_splits=5)
            fold_accuracy, fold_f1, fold_auc = [], [], []
            for train_idx, valid_idx in splitter.split(x, y, groups=trace_ids):
                fold_scaler = StandardScaler()
                x_train = fold_scaler.fit_transform(np.hstack((sig[train_idx], env[train_idx])))
                x_valid = fold_scaler.transform(np.hstack((sig[valid_idx], env[valid_idx])))
                fold_model = _classifier(settings["classification_method"])
                fold_model.fit(x_train, y[train_idx])
                fold_prediction = fold_model.predict(x_valid)
                fold_probability = fold_model.predict_proba(x_valid)[:, 1]
                fold_accuracy.append(accuracy_score(y[valid_idx], fold_prediction))
                fold_f1.append(f1_score(y[valid_idx], fold_prediction, zero_division=0))
                if np.unique(y[valid_idx]).size > 1:
                    fold_auc.append(roc_auc_score(y[valid_idx], fold_probability))
            metrics["cv_accuracy"] = float(np.mean(fold_accuracy))
            metrics["cv_f1"] = float(np.mean(fold_f1))
            if fold_auc:
                metrics["cv_auc"] = float(np.mean(fold_auc))
        model.fit(x, y)
        probabilities = model.predict_proba(x)[:, 1]
        labels = (probabilities >= 0.5).astype(int)
        metrics.update({"accuracy": float(accuracy_score(y, labels)),
                        "precision": float(precision_score(y, labels, zero_division=0)),
                        "recall": float(recall_score(y, labels, zero_division=0)),
                        "f1": float(f1_score(y, labels, zero_division=0)),
                        "auc": float(roc_auc_score(y, probabilities))})
        response = probabilities
        target = labels == 1
        method = settings["classification_method"]
    else:
        space = settings["feature_space"]
        features = np.hstack((corr, env_corr)) if space == "corr" else raw if space == "raw" else np.hstack((raw, corr, env_corr))
        scaler = StandardScaler()
        features = scaler.fit_transform(features)
        if features.shape[1] > 30 and space != "corr":
            features = PCA(n_components=min(20, features.shape[1], features.shape[0]-1), random_state=42).fit_transform(features)
        method = settings["cluster_method"]
        k = int(settings.get("n_clusters", 5))
        if settings.get("cluster_mode") == "auto" and method != "dbscan":
            sample_size = min(4000 if method == "agglomerative" else 8000, len(features))
            rng = np.random.default_rng(42)
            sample_idx = rng.choice(len(features), sample_size, replace=False)
            sample = features[sample_idx]
            k_max = min(max(2, int(settings.get("max_clusters", 15))), sample_size - 1)
            if k_max < 2:
                raise ValueError("Для автоматического подбора нужно минимум три окна")
            from sklearn.metrics import calinski_harabasz_score, silhouette_score
            hierarchy = None
            if method == "agglomerative":
                from scipy.cluster.hierarchy import linkage
                hierarchy = linkage(sample, method="ward")
            scores = []
            for candidate in range(2, k_max + 1):
                if hierarchy is not None:
                    from scipy.cluster.hierarchy import fcluster
                    candidate_labels = fcluster(hierarchy, t=candidate, criterion="maxclust") - 1
                else:
                    candidate_labels = _model(method, candidate).fit_predict(sample)
                if len(np.unique(candidate_labels)) < 2:
                    scores.append((-1.0, 0.0))
                    continue
                sil = silhouette_score(sample, candidate_labels, sample_size=min(1500, len(sample)), random_state=42)
                ch = calinski_harabasz_score(sample, candidate_labels)
                scores.append((float(sil), float(ch)))
            sil_values = np.asarray([score[0] for score in scores])
            ch_values = np.asarray([score[1] for score in scores])
            sil_scaled = (sil_values - sil_values.min()) / (sil_values.max() - sil_values.min() + 1e-12)
            ch_scaled = (ch_values - ch_values.min()) / (ch_values.max() - ch_values.min() + 1e-12)
            k = int(np.argmax(sil_scaled + ch_scaled)) + 2
        model = _model(method, k)
        if method == "dbscan":
            model.set_params(eps=float(settings["eps"]), min_samples=int(settings["min_samples"]))
        if method == "ensemble":
            cluster_labels = _ensemble_labels(features, k)
        elif method == "agglomerative" and len(features) > 4000:
            fit_n = min(4000, len(features))
            rng = np.random.default_rng(42)
            fit_idx = rng.choice(len(features), fit_n, replace=False)
            sublabels = model.fit_predict(features[fit_idx])
            from sklearn.neighbors import NearestCentroid
            projector = NearestCentroid().fit(features[fit_idx], sublabels)
            cluster_labels = projector.predict(features)
        else:
            cluster_labels = model.fit_predict(features)
        valid_clusters = np.unique(cluster_labels[cluster_labels >= 0])
        if not len(valid_clusters):
            raise ValueError("Алгоритм не сформировал ни одного кластера")
        scores = []
        for cluster in valid_clusters:
            mask = cluster_labels == cluster
            score = float(corr_all[mask].max()) if settings.get("target_criterion") == "max" else float(0.7*corr_all[mask].mean() + 0.3*np.percentile(corr_all[mask], 90))
            scores.append(score)
        target_cluster = valid_clusters[int(np.argmax(scores))]
        target = cluster_labels == target_cluster
        env_floor = np.percentile(env_corr_all[target], 10)
        quality = target & (env_corr_all > env_floor)
        target = quality if quality.mean() >= 0.02 else target
        response = corr_all
        labels = cluster_labels
        metrics = {"clusters": int(len(valid_clusters)), "target_cluster": int(target_cluster),
                   "target_share_pct": float(target.mean()*100), "mean_correlation": float(corr_all[target].mean())}
        if settings.get("run_analytics"):
            from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
            sample_n = min(5000, len(features))
            rng = np.random.default_rng(42)
            metric_idx = rng.choice(len(features), sample_n, replace=False)
            metric_labels = cluster_labels[metric_idx]
            # Ignore DBSCAN noise for internal cluster metrics.
            metric_keep = metric_labels >= 0
            metric_x = features[metric_idx][metric_keep]
            metric_y = metric_labels[metric_keep]
            if len(np.unique(metric_y)) > 1 and len(metric_y) > len(np.unique(metric_y)):
                metrics.update({
                    "silhouette": float(silhouette_score(metric_x, metric_y, sample_size=min(2000, len(metric_y)), random_state=42)),
                    "calinski_harabasz": float(calinski_harabasz_score(metric_x, metric_y)),
                    "davies_bouldin": float(davies_bouldin_score(metric_x, metric_y)),
                })
    # Each window is represented by its starting sample, matching the notebook's correlation volume.
    corr_len = cube.shape[1] - win_len + 1
    response_cube = np.zeros((cube.shape[0], corr_len), dtype=np.float32)
    class_cube = np.full((cube.shape[0], corr_len), -1, dtype=np.int16)
    np.maximum.at(response_cube, (trace_ids, starts), response.astype(np.float32))
    class_cube[trace_ids, starts] = labels.astype(np.int16)

    if settings["analysis_type"] == "clustering":
        cluster_order = sorted(
            (int(cluster) for cluster in np.unique(labels) if cluster >= 0),
            key=lambda cluster: float(corr_all[labels == cluster].mean()),
            reverse=True,
        )
        class_ids = {cluster: index for index, cluster in enumerate(cluster_order)}
        display_labels = np.full(labels.shape, -1, dtype=np.int16)
        for cluster, class_id in class_ids.items():
            display_labels[labels == cluster] = class_id
        display_class_cube = np.full(class_cube.shape, -1, dtype=np.int16)
        display_class_cube[trace_ids, starts] = display_labels
    else:
        cluster_order = [int(label) for label in np.unique(labels)]
        display_labels = labels.astype(np.int16)
        display_class_cube = class_cube.copy()

    facies = []
    for label in np.unique(labels):
        member = labels == label
        facies.append({
            "label": int(label),
            "mean": sig[member].mean(axis=0),
            "std": sig[member].std(axis=0),
            "share_pct": float(member.mean() * 100),
        })

    out = Path(output_dir)
    response_path = str(out / f"final_{method}_cube.sgy")
    class_path = str(out / f"class_cube_{method}_trimmed.sgy")
    trimmed_response_path = str(out / f"{method}_cube_trimmed.sgy")
    from backend.segy_export import export_cube

    export_cube(response_cube, response_path, settings["segy_path"], data, cube_start, dt)
    time_axis = cube_start + np.arange(corr_len) * dt
    trim_start = max(float(time_axis[0]), float(np.nanmin(data.top_ms)) - 10.0)
    trim_end = min(float(time_axis[-1]), float(np.nanmax(data.bottom_ms)) + 10.0)
    trim_start_idx = int(np.searchsorted(time_axis, trim_start, side="left"))
    trim_end_idx = int(np.searchsorted(time_axis, trim_end, side="right"))
    if trim_end_idx <= trim_start_idx:
        raise ValueError("Поверхности TOP/BOT не пересекаются со временем куба")
    trimmed_start_ms = float(time_axis[trim_start_idx])
    trimmed_response = response_cube[:, trim_start_idx:trim_end_idx]
    trimmed_class = display_class_cube[:, trim_start_idx:trim_end_idx].astype(np.float32)
    no_data_class = len(cluster_order)
    trimmed_class[trimmed_class < 0] = no_data_class
    export_cube(trimmed_response, trimmed_response_path, settings["segy_path"], data, trimmed_start_ms, dt)
    export_cube(trimmed_class, class_path, settings["segy_path"], data, trimmed_start_ms, dt)
    return {"method": method, "metrics": metrics, "response_cube": response_cube,
            "class_cube": class_cube, "display_class_cube": display_class_cube,
            "cluster_order": cluster_order, "facies": facies,
            "response_path": response_path, "trimmed_response_path": trimmed_response_path,
            "class_path": class_path,
            "window_count": int(len(starts)), "trace_ids": trace_ids, "starts": starts,
            "dt_ms": dt, "start_ms": float(cube_start),
            "trimmed_start_ms": trimmed_start_ms,
            "corr": corr_all, "env_corr": env_corr_all, "labels": labels,
            "display_labels": display_labels, "target_cluster": int(target_cluster) if settings["analysis_type"] == "clustering" else None}
