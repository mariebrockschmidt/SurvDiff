import torch
import numpy as np
import pandas as pd
import os
import pickle
from sklearn import metrics
from scipy import stats
from typing import Tuple, Optional
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.neighbors import NearestNeighbors
from IPython.display import display
from geomloss import SamplesLoss
from scipy.spatial.distance import jensenshannon
from scipy.integrate import trapezoid
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, pairwise_logrank_test
from sksurv.metrics import brier_score, concordance_index_ipcw

RAND = 42

def train(data):
    train_data, _ = train_test_split(data, random_state=RAND)
    return train_data

def test(data):
    _, test_data = train_test_split(data, random_state=RAND)
    return test_data

def unpack(df, target_column, time_to_event_column):
    X = df.drop(columns=[target_column, time_to_event_column])
    T = df[time_to_event_column]
    E = df[target_column]
    return X, T, E

def load_saved_dataset(filename, target_column_name, time_to_event_column_name):
    df = pd.read_csv(filename)
    th = df[time_to_event_column_name]
    time_horizons = np.linspace(th.min(), th.max(), num=5)[1:-1].tolist()
    return df, target_column_name, time_to_event_column_name, time_horizons


def evaluate_c_index(
    # from https://github.com/vanderschaarlab/synthcity
    T_train: np.ndarray,
    Y_train: np.ndarray,
    Prediction: np.ndarray,
    T_test: np.ndarray,
    Y_test: np.ndarray,
    Time: float,
) -> float:
    """Helper for evaluating the C-INDEX metric."""
    T_train = pd.Series(T_train)
    Y_train = pd.Series(Y_train)
    T_test = pd.Series(T_test)
    Y_test = pd.Series(Y_test)
    Prediction = np.asarray(Prediction).squeeze()

    Y_train_structured = [
        (Y_train.iloc[i], T_train.iloc[i]) for i in range(len(Y_train))
    ]
    Y_train_structured = np.array(
        Y_train_structured, dtype=[("status", "bool"), ("time", "<f8")]
    )

    Y_test_structured = [(Y_test.iloc[i], T_test.iloc[i]) for i in range(len(Y_test))]
    Y_test_structured = np.array(
        Y_test_structured, dtype=[("status", "bool"), ("time", "<f8")]
    )

    return concordance_index_ipcw(
        Y_train_structured, Y_test_structured, Prediction, tau=Time
    )

def evaluate_brier_score(
    # from https://github.com/vanderschaarlab/synthcity
    T_train: np.ndarray,
    Y_train: np.ndarray,
    Prediction: np.ndarray,
    T_test: np.ndarray,
    Y_test: np.ndarray,
    Time: float,
) -> float:
    """Helper for evaluating the Brier score."""
    T_train = pd.Series(T_train)
    Y_train = pd.Series(Y_train)
    T_test = pd.Series(T_test)
    Y_test = pd.Series(Y_test)

    Y_train_structured = [
        (Y_train.iloc[i], T_train.iloc[i]) for i in range(len(Y_train))
    ]
    Y_train_structured = np.array(
        Y_train_structured, dtype=[("status", "bool"), ("time", "<f8")]
    )

    Y_test_structured = [(Y_test.iloc[i], T_test.iloc[i]) for i in range(len(Y_test))]
    Y_test_structured = np.array(
        Y_test_structured, dtype=[("status", "bool"), ("time", "<f8")]
    )

    return brier_score(
        Y_train_structured, Y_test_structured, 1 - Prediction, times=Time
    )[1]

def wasserstein_distance(X, X_syn):
    # from https://github.com/vanderschaarlab/synthcity
    X_ = X.to_numpy().reshape(len(X), -1)
    X_syn_ = X_syn.to_numpy().reshape(len(X_syn), -1)

    if len(X_) > len(X_syn_):
        X_syn_ = np.concatenate(
            [X_syn_, np.zeros((len(X_) - len(X_syn_), X_.shape[1]))]
        )

    scaler = MinMaxScaler().fit(X_)
    X_ = scaler.transform(X_)
    X_syn_ = scaler.transform(X_syn_)

    # Ensure arrays are contiguous before converting to tensors
    X_ = np.ascontiguousarray(X_)
    X_syn_ = np.ascontiguousarray(X_syn_)

    X_ten = torch.from_numpy(X_).contiguous()
    Xsyn_ten = torch.from_numpy(X_syn_).contiguous()
    OT_solver = SamplesLoss(loss="sinkhorn")

    return [("wasserstein_distance", OT_solver(X_ten, Xsyn_ten).cpu().numpy().item())]

def jensen_shannon_distance(X_gt: pd.DataFrame, X_syn: pd.DataFrame, histogram_bins: int = 10) -> list:
    # from https://github.com/vanderschaarlab/synthcity
    stats_gt = {}
    stats_syn = {}
    stats = {}

    for col in X_gt.columns: 
        local_bins = min(histogram_bins, len(X_gt[col].unique()))
        X_gt_bin, gt_bins = pd.cut(X_gt[col], bins=local_bins, retbins=True)
        X_syn_bin = pd.cut(X_syn[col], bins=gt_bins)
        stats_gt[col], stats_syn[col] = X_gt_bin.value_counts(
            dropna=True, normalize=True
        ).align(
            X_syn_bin.value_counts(dropna=True, normalize=True),
            join="outer",
            axis=0,
            fill_value=0,
        )
        stats_gt[col] += 1
        stats_syn[col] += 1

        stats[col] = jensenshannon(stats_gt[col], stats_syn[col])
        if np.isnan(stats[col]):
            raise RuntimeError("NaNs in prediction")

    return [("jensen_shannon_distance", sum(stats.values()) / len(stats.keys()))]

def _get_conditional_probs_from_survival(surv):
    conditional_preds = 1 - (surv / surv.shift(1, axis=1).fillna(1))
    conditional_preds = conditional_preds.fillna(0)
    return conditional_preds

def _compute_greenwood_variance(kmf: KaplanMeierFitter, t: float) -> float:
    try:
        event_table = kmf.event_table
        timeline = event_table.index
        at_risk = event_table['at_risk']
        events = event_table['observed']
    except AttributeError:
        timeline = kmf.timeline
        try:
            at_risk = kmf.durations.value_counts().sort_index().cumsum()[::-1]
            events = kmf.event_observed.value_counts().sort_index()
        except Exception:
            return 1e-8
    
    relevant_times = timeline[timeline <= t]
    
    if len(relevant_times) == 0:
        return 1e-8
    
    variance = 0.0
    survival_prob = kmf.predict(t)
    
    for time_point in relevant_times:
        if time_point in at_risk.index and time_point in events.index:
            n_risk = at_risk[time_point]
            n_events = events[time_point]
            
            if n_risk > 0 and n_risk > n_events:
                variance += n_events / (n_risk * (n_risk - n_events))
    
    greenwood_var = (survival_prob ** 2) * variance
    
    return max(greenwood_var, 1e-8)  # Avoid division by zero

def _compute_rmst(kmf: KaplanMeierFitter, tau: float) -> float:
    timeline = kmf.timeline[kmf.timeline <= tau]
    survival_probs = [kmf.predict(t) for t in timeline]
    
    if len(timeline) == 0:
        return 0.0
    
    if timeline[-1] < tau:
        timeline = np.append(timeline, tau)
        survival_probs.append(kmf.predict(tau))
    
    # Calculate RMST using trapezoidal integration
    rmst = trapezoid(survival_probs, timeline)
    
    return rmst

def km_survival_function(
    T: np.ndarray, E: np.ndarray
) -> Tuple[KaplanMeierFitter, np.ndarray, np.ndarray, np.ndarray]:
    kmf = KaplanMeierFitter().fit(T, E)
    surv_fn = kmf.survival_function_.T.reset_index(drop=True)
    if len(surv_fn.columns) < 2:
        raise RuntimeError("invalid survival function for extrapolation")

    hazards = _get_conditional_probs_from_survival(surv_fn)
    constant_hazard = hazards.values[:, -1:].mean(axis=1)[0]

    return kmf, surv_fn, hazards, constant_hazard

def nonparametric_distance(
    real: Tuple[np.ndarray, np.ndarray],
    syn: Tuple[np.ndarray, np.ndarray],
    n_points: int = 1000,
) -> Tuple:
    
    real_T, real_E = real
    syn_T, syn_E = syn

    Tmax = max(real_T.max(), syn_T.max())
    Tmin = min(real_T.min(), syn_T.min())
    Tmin = max(0, Tmin)

    # Build KMs
    real_kmf, real_surv, real_hazards, real_constant_hazard = km_survival_function(
        real_T, real_E
    )
    syn_kmf, syn_surv, syn_hazards, syn_constant_hazard = km_survival_function(
        syn_T, syn_E
    )

    # sanity checks
    if real_T.size == 0 or syn_T.size == 0:
        raise ValueError("Empty evaluation sets")

    t_real_last = np.max(real_T[real_E == 1]) if np.any(real_E == 1) else np.max(real_T)
    t_syn_last  = np.max(syn_T[syn_E == 1])   if np.any(syn_E == 1)  else np.max(syn_T)
    t0 = Tmin
    tau_end = min(Tmax, t_real_last, t_syn_last)
    if tau_end <= t0:
        return 0.0, 0.0, 0.0, 0.0  # degenerate

    time_points = np.linspace(t0, tau_end, n_points)

    real_preds = np.array([real_kmf.predict(t) for t in time_points])
    syn_preds  = np.array([syn_kmf.predict(t)  for t in time_points])

    mask = ~(np.isnan(real_preds) | np.isnan(syn_preds))
    time_points = time_points[mask]
    real_preds  = real_preds[mask]
    syn_preds   = syn_preds[mask]
    if time_points.size < 2:
        return 0.0, 0.0, 0.0, 0.0

    tau = time_points[-1] - time_points[0]
    eps = 1e-12

    rmst_real = np.trapz(real_preds, time_points)
    rmst_syn  = np.trapz(syn_preds,  time_points)
    rmst_gap  = abs(rmst_syn - rmst_real) / max(tau, eps)  # in [0, 1]

    se = (syn_preds - real_preds) ** 2
    km_mse = np.trapz(se, time_points) / max(tau, eps)

    greenwood_mse_sum = 0.0
    greenwood_var_sum = 0.0
    
    for t in time_points:
        real_surv = float(real_kmf.predict(t))
        syn_surv = float(syn_kmf.predict(t))
        
        var_real = _compute_greenwood_variance(real_kmf, t)
        var_syn = _compute_greenwood_variance(syn_kmf, t)
        
        total_var = var_real + var_syn
        if total_var > eps:
            greenwood_mse_sum += (real_surv - syn_surv) ** 2
            greenwood_var_sum += total_var
    
    greenwood_km_mse = greenwood_mse_sum / greenwood_var_sum if greenwood_var_sum > eps else 0.0

    sightedness = (t_real_last - t_syn_last) / max(tau, eps)

    return rmst_gap, greenwood_km_mse, km_mse, sightedness

def _compute_ipcw_km_curve(T: np.ndarray, E: np.ndarray, n_points: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
   
    eps = 1e-12
    
    censoring_indicator = 1 - E  # 1 if censored, 0 if event
    
    if np.sum(censoring_indicator) == 0:
        kmf = KaplanMeierFitter().fit(T, E)
        Tmax = T.max()
        Tmin = max(0, T.min())
        time_points = np.linspace(Tmin, Tmax, n_points)
        survival_probs = np.array([kmf.predict(t) for t in time_points])
        return time_points, survival_probs
    
    censoring_kmf = KaplanMeierFitter().fit(T, censoring_indicator)
    
    event_times = np.sort(np.unique(T[E == 1]))
    
    if len(event_times) == 0:
        Tmax = T.max()
        Tmin = max(0, T.min())
        time_points = np.linspace(Tmin, Tmax, n_points)
        return time_points, np.ones(n_points)
    
    G_at_T = np.array([censoring_kmf.predict(t) for t in T])
    G_at_T = np.maximum(G_at_T, eps)  # Numerical stability
    
    ipcw_hazards = []
    ipcw_times = []
    
    for t_k in event_times:
        G_t = censoring_kmf.predict(t_k)
        G_t = max(G_t, eps)  # Numerical stability
        
        weights = np.where(T <= t_k, 1.0 / G_at_T, 1.0 / G_t)
        
        event_at_tk = (T == t_k) & (E == 1)
        weighted_events = np.sum(weights[event_at_tk])
        
        at_risk_at_tk = T >= t_k
        weighted_at_risk = np.sum(weights[at_risk_at_tk])
        
        if weighted_at_risk > eps:
            h_ipcw = weighted_events / weighted_at_risk
            ipcw_hazards.append(h_ipcw)
            ipcw_times.append(t_k)
    
    ipcw_hazards = np.array(ipcw_hazards)
    ipcw_times = np.array(ipcw_times)
    
    Tmax = T.max()
    Tmin = max(0, T.min())
    time_points = np.linspace(Tmin, Tmax, n_points)
    
    ipcw_survival = np.ones(len(time_points))
    survival_factors = 1 - ipcw_hazards  # Compute once
    
    for i, t in enumerate(time_points):
        mask = ipcw_times <= t
        if np.any(mask):
            ipcw_survival[i] = np.prod(survival_factors[mask])
    
    return time_points, ipcw_survival

def compute_ipcw_km_mse(real_T: np.ndarray, real_E: np.ndarray, 
                        syn_T: np.ndarray, syn_E: np.ndarray,
                        n_points: int = 1000) -> float:
    eps = 1e-12
    
    # Handle edge cases
    if real_T.size == 0 or syn_T.size == 0:
        return 0.0
    
    real_times, real_ipcw_surv = _compute_ipcw_km_curve(real_T, real_E, n_points)
    syn_times, syn_ipcw_surv = _compute_ipcw_km_curve(syn_T, syn_E, n_points)
    
    t_min = max(real_times.min(), syn_times.min())
    t_max = min(real_times.max(), syn_times.max())
    
    if t_max <= t_min:
        return 0.0  # Degenerate case
    
    common_grid = np.linspace(t_min, t_max, n_points)
    
    # Interpolate both curves to common grid
    real_surv_interp = np.interp(common_grid, real_times, real_ipcw_surv)
    syn_surv_interp = np.interp(common_grid, syn_times, syn_ipcw_surv)
    
    # Compute MSE
    squared_errors = (real_surv_interp - syn_surv_interp) ** 2
    
    tau = t_max - t_min
    ipcw_km_mse = np.trapz(squared_errors, common_grid) / max(tau, eps)
    
    return ipcw_km_mse

def evaluate_km_divergence(real_X, real_T, real_E, syn_X, syn_T, syn_E):
    rmst_gap, greenwood_km_mse, km_mse, sightedness = nonparametric_distance(
        (real_T, real_E), (syn_T, syn_E)
    )
    
    real_kmf = KaplanMeierFitter().fit(real_T, real_E)
    syn_kmf = KaplanMeierFitter().fit(syn_T, syn_E)
    
    Tmax = max(real_T.max(), syn_T.max())
    Tmin = min(real_T.min(), syn_T.min())
    Tmin = max(0, Tmin)
    
    time_points = np.linspace(Tmin, Tmax, 1000)
    opt = []
    abs_opt = []
    
    for t in time_points:
        real_pred = real_kmf.predict(t)
        syn_pred = syn_kmf.predict(t)
        if not (np.isnan(real_pred) or np.isnan(syn_pred)):
            opt.append(syn_pred - real_pred)
            abs_opt.append(abs(syn_pred - real_pred))
    
    if len(opt) > 0:
        optimism = trapezoid(opt, time_points[:len(opt)]) / Tmax
        abs_optimism = trapezoid(abs_opt, time_points[:len(abs_opt)]) / Tmax
    else:
        optimism = 0.0
        abs_optimism = 0.0
    
    ipcw_km_mse = compute_ipcw_km_mse(real_T, real_E, syn_T, syn_E)
    
    return [
        ("optimism", optimism), 
        ("km divergence", abs_optimism), 
        ("sightedness", sightedness),
        ("km_mse", km_mse),
        ("greenwood_km_mse", greenwood_km_mse),  # Simple Greenwood KM MSE as requested
        ("rmst_gap", rmst_gap),
        ("ipcw_km_mse", ipcw_km_mse)  # IPCW-weighted KM MSE
    ]

def evaluate_log_rank_test(real_T, real_E, syn_T, syn_E):
    try:
        from lifelines.statistics import logrank_test
        
        # Combine the data and create group labels
        T_combined = np.concatenate([real_T, syn_T])
        E_combined = np.concatenate([real_E, syn_E])
        groups = np.concatenate([np.zeros(len(real_T)), np.ones(len(syn_T))])
        
        df = pd.DataFrame({
            'duration': T_combined,
            'event': E_combined,
            'group': groups
        })
        
        results = logrank_test(
            durations_A=df[df['group'] == 0]['duration'],
            durations_B=df[df['group'] == 1]['duration'],
            event_observed_A=df[df['group'] == 0]['event'],
            event_observed_B=df[df['group'] == 1]['event']
        )
        
        return [("log_rank", results.test_statistic)]
    
    except Exception as e:
        print(f"Warning: log-rank test failed with error: {e}")
        return [("log_rank", np.nan)]

def evaluate_breslow_test(real_T, real_E, syn_T, syn_E):
    try:
        from lifelines.statistics import multivariate_logrank_test
        
        # Combine the data and create group labels
        T_combined = np.concatenate([real_T, syn_T])
        E_combined = np.concatenate([real_E, syn_E])
        groups = np.concatenate([np.zeros(len(real_T)), np.ones(len(syn_T))])
        

        df = pd.DataFrame({
            'duration': T_combined,
            'event': E_combined,
            'group': groups
        })
        
        # Run Breslow test (Wilcoxon, weightings='wilcoxon')
        results = multivariate_logrank_test(
            df['duration'],
            df['group'],
            df['event'],
            weightings='wilcoxon'
        )
        
        return [("breslow", results.test_statistic)]
    
    except Exception as e:
        print(f"Warning: Breslow test failed with error: {e}")
        return [("breslow", np.nan)]

def evaluate_tarone_ware_test(real_T, real_E, syn_T, syn_E):

    try:
        from lifelines.statistics import multivariate_logrank_test
        
        # Combine the data and create group labels
        T_combined = np.concatenate([real_T, syn_T])
        E_combined = np.concatenate([real_E, syn_E])
        groups = np.concatenate([np.zeros(len(real_T)), np.ones(len(syn_T))])
        
        df = pd.DataFrame({
            'duration': T_combined,
            'event': E_combined,
            'group': groups
        })
        
        # Run Tarone-Ware test (weightings='tarone-ware')
        results = multivariate_logrank_test(
            df['duration'],
            df['group'],
            df['event'],
            weightings='tarone-ware'
        )
        
        # Return the test statistic (lower is better - curves are more similar)
        return [("tarone_ware", results.test_statistic)]
    
    except Exception as e:
        print(f"Warning: Tarone-Ware test failed with error: {e}")
        return [("tarone_ware", np.nan)]



def _compute_pairwise_distance(
    data_x: np.ndarray, data_y: Optional[np.ndarray] = None
) -> np.ndarray:
    if data_y is None:
        data_y = data_x
    dists = metrics.pairwise_distances(data_x, data_y)
    return dists

def _get_kth_value(unsorted: np.ndarray, k: int, axis: int = -1) -> np.ndarray:
    indices = np.argpartition(unsorted, k, axis=axis)[..., :k]
    k_smallests = np.take_along_axis(unsorted, indices, axis=axis)
    kth_values = k_smallests.max(axis=axis)
    return kth_values

def _compute_nearest_neighbour_distances(
    input_features: np.ndarray, nearest_k: int
) -> np.ndarray:
    distances = _compute_pairwise_distance(input_features)
    radii = _get_kth_value(distances, k=nearest_k + 1, axis=-1)
    return radii

def evaluate_prdc(X_real: pd.DataFrame, X_syn: pd.DataFrame, nearest_k: int = 5) -> list:
    X_ = X_real.to_numpy().reshape(len(X_real), -1)
    X_syn_ = X_syn.to_numpy().reshape(len(X_syn), -1)
    
    real_nearest_neighbour_distances = _compute_nearest_neighbour_distances(X_, nearest_k)
    fake_nearest_neighbour_distances = _compute_nearest_neighbour_distances(X_syn_, nearest_k)
    distance_real_fake = _compute_pairwise_distance(X_, X_syn_)
    
    precision = (
        (distance_real_fake < real_nearest_neighbour_distances[:, np.newaxis])
        .any(axis=0)
        .mean()
    )
    
    recall = (
        (distance_real_fake < fake_nearest_neighbour_distances[np.newaxis, :])
        .any(axis=1)
        .mean()
    )
    
    density = (1.0 / float(nearest_k)) * (
        distance_real_fake < real_nearest_neighbour_distances[:, np.newaxis]
    ).sum(axis=0).mean()
    
    coverage = (
        distance_real_fake.min(axis=1) < real_nearest_neighbour_distances
    ).mean()
    
    return [
        ("precision", precision),
        ("recall", recall),
        ("density", density),
        ("coverage", coverage)
    ]

def evaluate_shape_error(X_real: pd.DataFrame, X_syn: pd.DataFrame) -> list:

    ks_statistics = []
    
    for col in X_real.columns:
        if col in X_syn.columns:
            ks_stat, p_value = stats.ks_2samp(X_real[col], X_syn[col])
            ks_statistics.append(ks_stat)  # Use the actual KS statistic, not binary threshold
    
    shape_error_rate = np.mean(ks_statistics) if ks_statistics else 0.0
    return [("shape_error_rate", shape_error_rate)]

def evaluate_trend_error(X_real: pd.DataFrame, X_syn: pd.DataFrame) -> list:

    corr_real = X_real.corr()
    corr_syn = X_syn.corr()
    
    n = len(corr_real)
    upper_tri_indices = np.triu_indices(n, k=1)
    
    real_corrs = corr_real.values[upper_tri_indices]
    syn_corrs = corr_syn.values[upper_tri_indices]
    
    abs_diff = np.abs(real_corrs - syn_corrs)
    trend_error_rate = np.mean(abs_diff)
    
    return [("trend_error_rate", trend_error_rate)]

def evaluate_dcr(
    X_real: pd.DataFrame,
    X_syn: pd.DataFrame,
    nearest_k: int = 5,
    X_test: Optional[pd.DataFrame] = None,
    num_col_idx: Optional[list] = None,
    cat_col_idx: Optional[list] = None,
) -> list:

    if X_test is None:
        X_real, X_test = train_test_split(X_real, test_size=0.3, random_state=42)

    if num_col_idx is None:
        num_col_idx = list(X_real.select_dtypes(include=[np.number]).columns)
    if cat_col_idx is None:
        cat_col_idx = [col for col in X_real.columns if col not in num_col_idx]

    num_ranges = []
    for col in num_col_idx:
        num_ranges.append(X_real[col].max() - X_real[col].min())
    num_ranges = np.array(num_ranges)
    num_ranges[num_ranges == 0] = 1.0  # Avoid division by zero

    num_real = X_real[num_col_idx].to_numpy() / num_ranges
    num_syn = X_syn[num_col_idx].to_numpy() / num_ranges
    num_test = X_test[num_col_idx].to_numpy() / num_ranges

    # One-hot encode categorical columns
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    cat_all = pd.concat([X_real[cat_col_idx], X_test[cat_col_idx]], axis=0).astype(str)
    encoder.fit(cat_all)
    cat_real_oh = encoder.transform(X_real[cat_col_idx].astype(str))
    cat_syn_oh = encoder.transform(X_syn[cat_col_idx].astype(str))
    cat_test_oh = encoder.transform(X_test[cat_col_idx].astype(str))

    # Concatenate numeric and categorical features
    real_np = np.concatenate([num_real, cat_real_oh], axis=1)
    syn_np = np.concatenate([num_syn, cat_syn_oh], axis=1)
    test_np = np.concatenate([num_test, cat_test_oh], axis=1)

    dcrs_real = np.min(np.abs(syn_np[:, None, :] - real_np[None, :, :]).sum(axis=2), axis=1)
    dcrs_test = np.min(np.abs(syn_np[:, None, :] - test_np[None, :, :]).sum(axis=2), axis=1)

    dcr = np.mean(dcrs_real < dcrs_test)

    return [("dcr", dcr)]

def evaluate_alpha_precision_beta_recall(X_real: pd.DataFrame, X_syn: pd.DataFrame) -> list:
    
    # Normalize data
    scaler = MinMaxScaler()
    X_real_norm = scaler.fit_transform(X_real)
    X_syn_norm = scaler.transform(X_syn)
    
    if len(X_real_norm) != len(X_syn_norm):
        # If different lengths, sample to match
        min_len = min(len(X_real_norm), len(X_syn_norm))
        X_real_norm = X_real_norm[:min_len]
        X_syn_norm = X_syn_norm[:min_len]
    
    emb_center = np.mean(X_real_norm, axis=0)
    
    n_steps = 30
    alphas = np.linspace(0, 1, n_steps)
    
    Radii = np.quantile(np.sqrt(np.sum((X_real_norm - emb_center) ** 2, axis=1)), alphas)
    
    synth_center = np.mean(X_syn_norm, axis=0)
    
    alpha_precision_curve = []
    beta_coverage_curve = []
    
    synth_to_center = np.sqrt(np.sum((X_syn_norm - emb_center) ** 2, axis=1))
    
    nbrs_real = NearestNeighbors(n_neighbors=2, n_jobs=-1, p=2).fit(X_real_norm)
    real_to_real, _ = nbrs_real.kneighbors(X_real_norm)
    
    nbrs_synth = NearestNeighbors(n_neighbors=1, n_jobs=-1, p=2).fit(X_syn_norm)
    real_to_synth, real_to_synth_args = nbrs_synth.kneighbors(X_real_norm)
    
    real_to_real = real_to_real[:, 1].squeeze()
    real_to_synth = real_to_synth.squeeze()
    real_to_synth_args = real_to_synth_args.squeeze()
    
    real_synth_closest = X_syn_norm[real_to_synth_args]
    
    real_synth_closest_d = np.sqrt(
        np.sum((real_synth_closest - synth_center) ** 2, axis=1)
    )
    closest_synth_Radii = np.quantile(real_synth_closest_d, alphas)
    
    for k in range(len(Radii)):
        precision_audit_mask = synth_to_center <= Radii[k]
        alpha_precision = np.mean(precision_audit_mask)
        
        beta_coverage = np.mean(
            (
                (real_to_synth <= real_to_real)
                * (real_synth_closest_d <= closest_synth_Radii[k])
            )
        )
        
        alpha_precision_curve.append(alpha_precision)
        beta_coverage_curve.append(beta_coverage)
    
    # Authenticity
    authen = real_to_real[real_to_synth_args] < real_to_synth
    authenticity = np.mean(authen)
    
    # Delta precision alpha
    Delta_precision_alpha = 1 - np.sum(
        np.abs(np.array(alphas) - np.array(alpha_precision_curve))
    ) / np.sum(alphas)
    
    # Delta coverage beta
    Delta_coverage_beta = 1 - np.sum(
        np.abs(np.array(alphas) - np.array(beta_coverage_curve))
    ) / np.sum(alphas)
    
    return [
        ("alpha_precision", max(0, Delta_precision_alpha)),  # Ensure non-negative
        ("beta_recall", max(0, Delta_coverage_beta)),        # Ensure non-negative
        ("authenticity", authenticity),
        ("delta_precision_alpha", max(0, Delta_precision_alpha)),  # Keep original names too
        ("delta_coverage_beta", max(0, Delta_coverage_beta))
    ]


def evaluate_all_statistical_metrics(
    X_real: pd.DataFrame, 
    X_syn: pd.DataFrame, 
    nearest_k: int = 5
) -> list:
    results = []
    results.extend(evaluate_prdc(X_real, X_syn, nearest_k))
    results.extend(evaluate_shape_error(X_real, X_syn))
    results.extend(evaluate_trend_error(X_real, X_syn))
    results.extend(evaluate_dcr(X_real, X_syn, nearest_k))
    results.extend(evaluate_alpha_precision_beta_recall(X_real, X_syn))
    return results

def evaluate_temporal_covariate_distance(
    real_datafile: str,
    syn_datafiles_dict: dict,
    target_column_name: str,
    tte_column_name: str,
    covariate_columns: list = None,
    event_type: str = "uncensored",
    interval_mode: str = "current",
    distance_metric: str = "jensen_shannon",
    n_intervals: int = 5,
    print_table: bool = True
) -> pd.DataFrame:
    
    # Load real data
    real_df = pd.read_csv(real_datafile)
    
    # Determine event mask
    if event_type == "censored":
        event_mask = real_df[target_column_name] == 0
    elif event_type == "uncensored":
        event_mask = real_df[target_column_name] == 1
    else:
        raise ValueError("event_type must be 'censored' or 'uncensored'")
    
    # Filter real data for selected event type
    real_filtered = real_df[event_mask].copy()
    
    if len(real_filtered) == 0:
        print(f"Warning: No {event_type} events found in real data")
        return pd.DataFrame()
    
    # Get max time for selected event type
    t_max = real_filtered[tte_column_name].max()
    t_min = real_filtered[tte_column_name].min()
    
    # Create time intervals
    time_intervals = np.linspace(t_min, t_max, n_intervals + 1)
    interval_labels = [f"T≤{time_intervals[i+1]:.1f}" for i in range(n_intervals)]
    
    if covariate_columns is None:
        covariate_columns = [col for col in real_df.columns 
                           if col not in [target_column_name, tte_column_name]]
    
    method_results = {}
    
    for method_name, syn_datafiles in syn_datafiles_dict.items():
        all_distances = []
        
        for syn_file in syn_datafiles:
            syn_df = pd.read_csv(syn_file)
            syn_filtered = syn_df[syn_df[target_column_name] == (0 if event_type == "censored" else 1)].copy()
            
            if len(syn_filtered) == 0:
                print(f"Warning: No {event_type} events found in {syn_file}")
                continue
            
            seed_distances = []
            
            for i in range(n_intervals):
                t_start = time_intervals[i]
                t_end = time_intervals[i + 1]
                
                if interval_mode == "current":
                    real_mask = (real_filtered[tte_column_name] > t_start) & (real_filtered[tte_column_name] <= t_end)
                    syn_mask = (syn_filtered[tte_column_name] > t_start) & (syn_filtered[tte_column_name] <= t_end)
                elif interval_mode == "cumulative":
                    real_mask = real_filtered[tte_column_name] <= t_end
                    syn_mask = syn_filtered[tte_column_name] <= t_end
                else:
                    raise ValueError("interval_mode must be 'current' or 'cumulative'")
                
                real_interval = real_filtered[real_mask][covariate_columns]
                syn_interval = syn_filtered[syn_mask][covariate_columns]
                
                if len(real_interval) == 0 or len(syn_interval) == 0:
                    seed_distances.append(np.nan)
                    continue
                
                # Compute distance
                if distance_metric == "jensen_shannon":
                    js_result = jensen_shannon_distance(real_interval, syn_interval, histogram_bins=10)
                    distance = js_result[0][1]  # Extract the distance value
                elif distance_metric == "wasserstein":
                    wd_result = wasserstein_distance(real_interval, syn_interval)
                    distance = wd_result[0][1]  # Extract the distance value
                else:
                    raise ValueError("distance_metric must be 'jensen_shannon' or 'wasserstein'")
                
                seed_distances.append(distance)
            
            all_distances.append(seed_distances)
        
        if len(all_distances) > 0:
            distances_array = np.array(all_distances)
            method_means = np.nanmean(distances_array, axis=0)
            method_stds = np.nanstd(distances_array, axis=0)
            method_results[method_name] = (method_means, method_stds)
        else:
            method_results[method_name] = (np.full(n_intervals, np.nan), np.full(n_intervals, np.nan))
    
    results_data = {}
    for method_name, (means, stds) in method_results.items():
        formatted_values = []
        for mean_val, std_val in zip(means, stds):
            if not np.isnan(mean_val):
                formatted_values.append(f"{mean_val:.4f} ± {std_val:.4f}")
            else:
                formatted_values.append("N/A")
        results_data[method_name] = formatted_values
    
    results_df = pd.DataFrame(results_data, index=interval_labels)
    
    interval_weights = []
    for i in range(n_intervals):
        t_start = time_intervals[i]
        t_end = time_intervals[i + 1]
        
        if interval_mode == "current":
            real_mask = (real_filtered[tte_column_name] > t_start) & (real_filtered[tte_column_name] <= t_end)
        elif interval_mode == "cumulative":
            real_mask = real_filtered[tte_column_name] <= t_end
        
        n_individuals = real_mask.sum()
        interval_weights.append(n_individuals)
    
    interval_weights = np.array(interval_weights)
    total_weight = interval_weights.sum()
    normalized_weights = interval_weights / total_weight if total_weight > 0 else np.ones(n_intervals) / n_intervals
    
    sum_row = {}
    for method_name, (means, stds) in method_results.items():
        sum_mean = np.nansum(means)
        sum_std = np.sqrt(np.nansum(stds**2))
        sum_row[method_name] = f"{sum_mean:.4f} ± {sum_std:.4f}"
    
    sum_df = pd.DataFrame([sum_row], index=['SUM'])
    results_df = pd.concat([results_df, sum_df])
    
    weighted_sum_row = {}
    for method_name, (means, stds) in method_results.items():
        weighted_mean = np.nansum(normalized_weights * means)
        weighted_std = np.sqrt(np.nansum((normalized_weights * stds) ** 2))
        weighted_sum_row[method_name] = f"{weighted_mean:.4f} ± {weighted_std:.4f}"
    
    weighted_sum_df = pd.DataFrame([weighted_sum_row], index=['WEIGHTED_SUM'])
    results_df = pd.concat([results_df, weighted_sum_df])
    
    if print_table:
        
        numeric_df = pd.DataFrame(index=results_df.index, columns=results_df.columns, dtype=object)
        for idx in results_df.index:
            for col in results_df.columns:
                val = results_df.loc[idx, col]
                if val != "N/A" and isinstance(val, str) and "±" in val:
                    parts = val.split("±")
                    mean_val = float(parts[0].strip())
                    std_val = float(parts[1].strip())
                    numeric_df.loc[idx, col] = (mean_val, std_val)
                else:
                    numeric_df.loc[idx, col] = "N/A"
        
        def highlight_best_row(row):
            row_name = row.name
            styles = []
            for col in numeric_df.columns:
                val = numeric_df.loc[row_name, col]
                if val != "N/A" and isinstance(val, tuple):
                    row_values = [numeric_df.loc[row_name, c] for c in numeric_df.columns 
                                 if numeric_df.loc[row_name, c] != "N/A" 
                                 and isinstance(numeric_df.loc[row_name, c], tuple)]
                    
                    if row_values:
                        # Lower is better for distance metrics
                        best_val = min(v[0] for v in row_values)
                        if val[0] == best_val:
                            styles.append("font-weight: bold")
                        else:
                            styles.append("")
                    else:
                        styles.append("")
                else:
                    styles.append("")
            return styles
        
        styler = results_df.style.apply(highlight_best_row, axis=1)
        
        caption = f"Temporal {distance_metric.upper()} Distance - {event_type.capitalize()} Events ({interval_mode.capitalize()} Mode)"
        styler.set_caption(caption).set_table_styles(
            [{'selector': 'caption',
              'props': [('font-size', '16px'), ('font-weight', 'bold')]}]
        )
        
        display(styler)
    
    return results_df


def evaluate_temporal_covariate_distance_multiple_datasets(
    dataset: str,
    modelnames: list,
    target_column_name: str = "event",
    tte_column_name: str = "duration",
    covariate_columns: list = None,
    event_type: str = "uncensored",
    interval_mode: str = "current",
    distance_metric: str = "jensen_shannon",
    n_intervals: int = 5,
    n_seeds: int = 10,
    print_table: bool = True,
    experiment: str = ""
) -> pd.DataFrame:
 
    real_datafile = f"../data/datasets_real/{dataset}_preprocessed.csv"
    
    folder_name = f"datasets_syn{experiment}" if experiment else "datasets_syn"
    
    if isinstance(modelnames, dict):
        syn_datafiles_dict = {}
        for display_name, model_name in modelnames.items():
            syn_datafiles_dict[display_name] = [
                f"../data/{folder_name}/{dataset}/{model_name}_seed{i}_{dataset}.csv"
                for i in range(n_seeds)
            ]
    else:
        syn_datafiles_dict = {}
        for model_name in modelnames:
            display_name = model_name.capitalize() if model_name.islower() else model_name
            syn_datafiles_dict[display_name] = [
                f"../data/{folder_name}/{dataset}/{model_name}_seed{i}_{dataset}.csv"
                for i in range(n_seeds)
            ]
    
    return evaluate_temporal_covariate_distance(
        real_datafile=real_datafile,
        syn_datafiles_dict=syn_datafiles_dict,
        target_column_name=target_column_name,
        tte_column_name=tte_column_name,
        covariate_columns=covariate_columns,
        event_type=event_type,
        interval_mode=interval_mode,
        distance_metric=distance_metric,
        n_intervals=n_intervals,
        print_table=print_table
    )



def evaluate_statistical_metrics_only(
    real_datafile: str,
    syn_datafile: str,
    target_column_name: str,
    tte_column_name: str,
) -> list:
    real_data, target_column, time_to_event_column, _ = load_saved_dataset(
        real_datafile, target_column_name, tte_column_name
    )
    syn_data, _, _, _ = load_saved_dataset(
        syn_datafile, target_column_name, tte_column_name
    )
    
    X_real, T_real, E_real = unpack(real_data, target_column, time_to_event_column)
    X_syn, T_syn, E_syn = unpack(syn_data, target_column, time_to_event_column)
    
    results = []
    results = results + jensen_shannon_distance(real_data, syn_data)
    results = results + wasserstein_distance(real_data, syn_data)
    results = results + evaluate_km_divergence(X_real, T_real, E_real, X_syn, T_syn, E_syn)
    results = results + evaluate_log_rank_test(T_real, E_real, T_syn, E_syn)
    results = results + evaluate_breslow_test(T_real, E_real, T_syn, E_syn)
    results = results + evaluate_tarone_ware_test(T_real, E_real, T_syn, E_syn)
    results = results + evaluate_all_statistical_metrics(real_data, syn_data, nearest_k=5)
    
    return results

def evaluate_model_performance_only(
    model,
    real_datafile: str,
    syn_datafile: str,
    n_folds: int,
    target_column_name: str,
    tte_column_name: str,
) -> list:
    real_data, target_column, time_to_event_column, horizons_real = load_saved_dataset(
        real_datafile, target_column_name, tte_column_name
    )
    syn_data, _, _, horizons_syn = load_saved_dataset(
        syn_datafile, target_column_name, tte_column_name
    )
    X_real_test, T_real_test, E_real_test = unpack(
        test(real_data), target_column, time_to_event_column
    )
    X_syn, T_syn, E_syn = unpack(syn_data, target_column, time_to_event_column)

    predictor_syn = model
    predictor_syn.fit(X_syn, T_syn, E_syn)
    save_predictor = [predictor_syn] * n_folds

    results = []

    def get_c_index_brier_score(
            cv_idx, X_train, X_test, T_train, T_test, Y_train, Y_test, time_horizons
    ):
        c_index = 0
        brier_score_val = 0
        train_max = T_train.max()
        T_test_copy = T_test.copy()
        T_test_copy[T_test_copy > train_max] = train_max

        model_local = save_predictor[cv_idx]
        pred = model_local.predict(X_test, time_horizons).to_numpy()

        for k in range(len(time_horizons)):
            eval_horizon = min(time_horizons[k], np.max(T_test_copy)-1)

            def get_score(fn):
                return fn(
                    T_train, Y_train, pred[:, k], T_test_copy, Y_test, eval_horizon
                )[0] / (len(time_horizons))
            
            c_index += get_score(evaluate_c_index)
            brier_score_val += get_score(evaluate_brier_score)

        return c_index, brier_score_val
    
    if n_folds == 1:
        cv_idx = 0
        X__test_train, X_test_test, T_test_train, T_test_test, Y_test_train, Y_test_test = train_test_split(
            X_real_test, T_real_test, E_real_test, random_state=RAND
        )
        local_time_horizons = [t for t in horizons_real]

        c_index, brier_score_val = get_c_index_brier_score(
            cv_idx, X__test_train, X_test_test, T_test_train, T_test_test, 
            Y_test_train, Y_test_test, local_time_horizons
        )

        results.append(("c_index", c_index))
        results.append(("brier_score", brier_score_val))
    else:
        crossval_c_results = []
        crossval_brier_results = []
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RAND)

        cv_idx = 0
        for train_idx, test_idx in skf.split(X_real_test, E_real_test):
            X_train = X_real_test.iloc[train_idx]
            E_train = E_real_test.iloc[train_idx]
            T_train = T_real_test.iloc[train_idx]

            X_test = X_real_test.iloc[test_idx]
            E_test = E_real_test.iloc[test_idx]
            T_test = T_real_test.iloc[test_idx]

            local_time_horizons = [t for t in horizons_real if t > np.min(T_test)]

            c_index, brier_score_val = get_c_index_brier_score(
                cv_idx, X_train, X_test, T_train, T_test, E_train, E_test, local_time_horizons
            )
            
            crossval_c_results.append(c_index)
            crossval_brier_results.append(brier_score_val)
            cv_idx += 1
    
        results.append(("c_index", sum(crossval_c_results)/len(crossval_c_results)))
        results.append(("brier_score", sum(crossval_brier_results)/len(crossval_brier_results)))

    return results

def evaluate_real_data_baseline(
    model,
    real_datafile: str,
    n_folds: int,
    target_column_name: str,
    tte_column_name: str,
) -> list:

    real_data, target_column, time_to_event_column, horizons_real = load_saved_dataset(
        real_datafile, target_column_name, tte_column_name
    )
    X_real, T_real, E_real = unpack(real_data, target_column, time_to_event_column)

    results = []

    def get_c_index_brier_score(
            X_train, X_test, T_train, T_test, Y_train, Y_test, time_horizons, model_instance
    ):
        c_index = 0
        brier_score_val = 0
        train_max = T_train.max()
        T_test_copy = T_test.copy()
        T_test_copy[T_test_copy > train_max] = train_max

        model_local = model_instance
        model_local.fit(X_train, T_train, Y_train)
        pred = model_local.predict(X_test, time_horizons).to_numpy()

        for k in range(len(time_horizons)):
            eval_horizon = min(time_horizons[k], np.max(T_test_copy)-1)

            def get_score(fn):
                return fn(
                    T_train, Y_train, pred[:, k], T_test_copy, Y_test, eval_horizon
                )[0] / (len(time_horizons))
            
            c_index += get_score(evaluate_c_index)
            brier_score_val += get_score(evaluate_brier_score)

        return c_index, brier_score_val
    
    if n_folds == 1:
        X_train, X_test, T_train, T_test, Y_train, Y_test = train_test_split(
            X_real, T_real, E_real, random_state=RAND
        )
        local_time_horizons = [t for t in horizons_real]

        c_index, brier_score_val = get_c_index_brier_score(
            X_train, X_test, T_train, T_test, 
            Y_train, Y_test, local_time_horizons, model
        )

        results.append(("c_index", c_index))
        results.append(("brier_score", brier_score_val))
    else:
        crossval_c_results = []
        crossval_brier_results = []
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RAND)

        for train_idx, test_idx in skf.split(X_real, E_real):
            X_train = X_real.iloc[train_idx]
            E_train = E_real.iloc[train_idx]
            T_train = T_real.iloc[train_idx]

            X_test = X_real.iloc[test_idx]
            E_test = E_real.iloc[test_idx]
            T_test = T_real.iloc[test_idx]

            local_time_horizons = [t for t in horizons_real if t > np.min(T_test)]

            c_index, brier_score_val = get_c_index_brier_score(
                X_train, X_test, T_train, T_test, E_train, E_test, local_time_horizons, model
            )
            
            crossval_c_results.append(c_index)
            crossval_brier_results.append(brier_score_val)
    
        results.append(("c_index", sum(crossval_c_results)/len(crossval_c_results)))
        results.append(("brier_score", sum(crossval_brier_results)/len(crossval_brier_results)))

    return results


def print_model_performance_scores(
    repeats: int, 
    modelname: str, 
    survivalmodel, 
    dataset: str, 
    targetcolumn: str, 
    ttecolumn: str, 
    print_results: bool,
    metrics_to_print: list = None,
    experiment: str = ""
):

    all_results = []

    def generate_score(metric):
        percentile_val = 1.96
        return (np.mean(metric), percentile_val * np.std(metric) / np.sqrt(len(metric)))

    def return_score(score):
        return (round(score[0], 4)), round(score[1], 4)
    
    def print_score(score) -> str:
        return str(round(score[0], 4)) + " +/- " + str(round(score[1], 4))

    folder_name = f"datasets_syn{experiment}" if experiment else "datasets_syn"

    for i in range(repeats):
        model = survivalmodel
        results = evaluate_model_performance_only(
            model, 
            f"../data/datasets_real/{dataset}_preprocessed.csv", 
            f"../data/{folder_name}/{dataset}/{modelname}_seed{i}_{dataset}.csv", 
            3, targetcolumn, ttecolumn
        )
        all_results = all_results + results

    brier_values = np.array([val for (key, val) in all_results if key == "brier_score"])
    cindex_values = np.array([val for (key, val) in all_results if key == "c_index"])

    all_metrics_dict = {
        "brier_score": brier_values,
        "c_index": cindex_values
    }

    if metrics_to_print is None:
        metrics_to_print = list(all_metrics_dict.keys())

    if print_results:
        print(f"=== Model Performance: {modelname} - {survivalmodel.name()} ===")
        for metric_name in metrics_to_print:
            if metric_name in all_metrics_dict and len(all_metrics_dict[metric_name]) > 0:
                print(f"{metric_name}: " + print_score(generate_score(all_metrics_dict[metric_name])))
        print("")

    result_dict = {}
    result_dict[(modelname, survivalmodel.name(), "brier_score")] = return_score(generate_score(brier_values))
    result_dict[(modelname, survivalmodel.name(), "c_index")] = return_score(generate_score(cindex_values))
    
    return result_dict

def print_statistical_metrics_scores(
    repeats: int, 
    modelname: str, 
    dataset: str, 
    targetcolumn: str, 
    ttecolumn: str, 
    print_results: bool,
    metrics_to_print: list = None,
    experiment: str = ""
):
 
    all_results = []

    def generate_score(metric):
        percentile_val = 1.96
        return (np.mean(metric), percentile_val * np.std(metric) / np.sqrt(len(metric)))

    def return_score(score):
        return (round(score[0], 4)), round(score[1], 4)
    
    def print_score(score) -> str:
        return str(round(score[0], 4)) + " +/- " + str(round(score[1], 4))

    folder_name = f"datasets_syn{experiment}" if experiment else "datasets_syn"

    for i in range(repeats):
        results = evaluate_statistical_metrics_only(
            f"../data/datasets_real/{dataset}_preprocessed.csv", 
            f"../data/{folder_name}/{dataset}/{modelname}_seed{i}_{dataset}.csv", 
            targetcolumn, ttecolumn
        )
        all_results = all_results + results

    # Extract all metrics
    wasserstein_values = np.array([val for (key, val) in all_results if key == "wasserstein_distance"])
    jensenshannon_values = np.array([val for (key, val) in all_results if key == "jensen_shannon_distance"])
    optimism_values = np.array([val for (key, val) in all_results if key == "optimism"])
    kmdivergence_values = np.array([val for (key, val) in all_results if key == "km divergence"])
    sightedness_values = np.array([val for (key, val) in all_results if key == "sightedness"])
    km_mse_values = np.array([val for (key, val) in all_results if key == "km_mse"])
    greenwood_km_mse_values = np.array([val for (key, val) in all_results if key == "greenwood_km_mse"])
    rmst_gap_values = np.array([val for (key, val) in all_results if key == "rmst_gap"])
    ipcw_km_mse_values = np.array([val for (key, val) in all_results if key == "ipcw_km_mse"])
    log_rank_values = np.array([val for (key, val) in all_results if key == "log_rank"])
    breslow_values = np.array([val for (key, val) in all_results if key == "breslow"])
    tarone_ware_values = np.array([val for (key, val) in all_results if key == "tarone_ware"])
    precision_values = np.array([val for (key, val) in all_results if key == "precision"])
    recall_values = np.array([val for (key, val) in all_results if key == "recall"])
    alpha_precision_values = np.array([val for (key, val) in all_results if key == "alpha_precision"])
    beta_recall_values = np.array([val for (key, val) in all_results if key == "beta_recall"])
    authenticity_values = np.array([val for (key, val) in all_results if key == "authenticity"])
    delta_precision_alpha_values = np.array([val for (key, val) in all_results if key == "delta_precision_alpha"])
    delta_coverage_beta_values = np.array([val for (key, val) in all_results if key == "delta_coverage_beta"])
    density_values = np.array([val for (key, val) in all_results if key == "density"])
    coverage_values = np.array([val for (key, val) in all_results if key == "coverage"])
    shape_error_values = np.array([val for (key, val) in all_results if key == "shape_error_rate"])
    trend_error_values = np.array([val for (key, val) in all_results if key == "trend_error_rate"])
    dcr_values = np.array([val for (key, val) in all_results if key == "dcr"])

    # Define all available metrics with their values
    all_metrics_dict = {
        "wasserstein_distance": wasserstein_values,
        "jensen_shannon_distance": jensenshannon_values,
        "optimism": optimism_values,
        "km_divergence": kmdivergence_values,
        "sightedness": sightedness_values,
        "km_mse": km_mse_values,
        "greenwood_km_mse": greenwood_km_mse_values,
        "rmst_gap": rmst_gap_values,
        "ipcw_km_mse": ipcw_km_mse_values,
        "log_rank": log_rank_values,
        "breslow": breslow_values,
        "tarone_ware": tarone_ware_values,
        "precision": precision_values,
        "recall": recall_values,
        "alpha_precision": alpha_precision_values,
        "beta_recall": beta_recall_values,
        "authenticity": authenticity_values,
        "delta_precision_alpha": delta_precision_alpha_values,
        "delta_coverage_beta": delta_coverage_beta_values,
        "density": density_values,
        "coverage": coverage_values,
        "shape_error_rate": shape_error_values,
        "trend_error_rate": trend_error_values,
        "dcr": dcr_values
    }

    # Determine which metrics to actually print
    if metrics_to_print is None:
        metrics_to_print = list(all_metrics_dict.keys())

    if print_results:
        print(f"=== Statistical Metrics: {modelname} ===")
        for metric_name in metrics_to_print:
            if metric_name in all_metrics_dict and len(all_metrics_dict[metric_name]) > 0:
                print(f"{metric_name}: " + print_score(generate_score(all_metrics_dict[metric_name])))
        print("")

    # Build result dictionary for all metrics (regardless of what's printed)
    result_dict = {}
    for metric_name, metric_values in all_metrics_dict.items():
        if len(metric_values) > 0:
            result_dict[(modelname, "statistical", metric_name)] = return_score(generate_score(metric_values))
    
    return result_dict

def print_real_data_baseline_scores(
    repeats: int,
    survivalmodel,
    dataset: str,
    targetcolumn: str,
    ttecolumn: str,
    print_results: bool,
    metrics_to_print: list = None
):

    all_results = []

    def generate_score(metric):
        percentile_val = 1.96
        return (np.mean(metric), percentile_val * np.std(metric) / np.sqrt(len(metric)))

    def return_score(score):
        return (round(score[0], 4)), round(score[1], 4)
    
    def print_score(score) -> str:
        return str(round(score[0], 4)) + " +/- " + str(round(score[1], 4))

    for i in range(repeats):
        model = survivalmodel
        results = evaluate_real_data_baseline(
            model,
            f"../data/datasets_real/{dataset}_preprocessed.csv",
            3, targetcolumn, ttecolumn
        )
        all_results = all_results + results

    brier_values = np.array([val for (key, val) in all_results if key == "brier_score"])
    cindex_values = np.array([val for (key, val) in all_results if key == "c_index"])

    # Define all available metrics with their values
    all_metrics_dict = {
        "brier_score": brier_values,
        "c_index": cindex_values
    }

    # Determine which metrics to actually print
    if metrics_to_print is None:
        metrics_to_print = list(all_metrics_dict.keys())

    if print_results:
        print(f"=== Real Data Baseline: {survivalmodel.name()} ===")
        for metric_name in metrics_to_print:
            if metric_name in all_metrics_dict and len(all_metrics_dict[metric_name]) > 0:
                print(f"{metric_name}: " + print_score(generate_score(all_metrics_dict[metric_name])))
        print("")

    result_dict = {}
    result_dict[("real_data", survivalmodel.name(), "brier_score")] = return_score(generate_score(brier_values))
    result_dict[("real_data", survivalmodel.name(), "c_index")] = return_score(generate_score(cindex_values))
    
    return result_dict


def save_metrics(
    experimentname: str, 
    pluginlist: list, 
    dataset: str, 
    repeats: int = 10,
    survival_models: list = None
):
 
    model_performance_dict = {}
    statistical_metrics_dict = {}
    
    for plugin in pluginlist:
        # Compute statistical metrics once per plugin
        statistical_metrics_dict.update(
            print_statistical_metrics_scores(
                repeats, plugin, dataset, "event", "duration", False
            )
        )
        
        if survival_models:
            for survival_model in survival_models:
                model_performance_dict.update(
                    print_model_performance_scores(
                        repeats, plugin, survival_model, dataset, "event", "duration", False
                    )
                )
    

    experiment_dir = f"../evaluation/results_{experimentname}"
    os.makedirs(experiment_dir, exist_ok=True)
    
    statistical_metrics_file = os.path.join(experiment_dir, f"{dataset}_statistical_metrics.pkl")
    with open(statistical_metrics_file, "wb") as f:
        pickle.dump(statistical_metrics_dict, f)
    
    model_performance_file = os.path.join(experiment_dir, f"{dataset}_model_performance.pkl")
    with open(model_performance_file, "wb") as f:
        pickle.dump(model_performance_dict, f)
    
    print("\nResults saved to:")
    print(f"- Statistical metrics: {statistical_metrics_file}")
    print(f"- Model performance: {model_performance_file}")
    
    return statistical_metrics_dict, model_performance_dict


def evaluate_single_combination(
    repeats: int, 
    plugin_name: str, 
    survival_model, 
    dataset: str, 
    target_column: str = "event", 
    tte_column: str = "duration",
    experiment: str = ""
):

    model_results = print_model_performance_scores(
        repeats, plugin_name, survival_model, dataset, target_column, tte_column, False, None, experiment
    )
    
    statistical_results = print_statistical_metrics_scores(
        repeats, plugin_name, dataset, target_column, tte_column, False, None, experiment
    )
    
    combined_results = {}
    
    model_name = survival_model.name()
    for key, value in model_results.items():
        if key[1] == model_name:  # This should match
            combined_results[key] = value
    
    for key, value in statistical_results.items():
        if key[1] == "statistical":
            new_key = (key[0], model_name, key[2])
            combined_results[new_key] = value
    
    return combined_results


def build_evaluation_dict_flexible(
    plugins: list,
    survival_models: list, 
    dataset: str,
    repeats: int = 10,
    target_column: str = "event",
    tte_column: str = "duration",
    metrics_to_print: list = None,
    experiment: str = "",
    include_real_baseline: bool = False
):
    all_scores = {}
    statistical_cache = {}  # Cache statistical metrics per plugin
    
    if include_real_baseline:
        print("Evaluating real data baseline...")
        for survival_model in survival_models:
            print(f"    Evaluating model: {survival_model.name()}")
            try:
                baseline_results = print_real_data_baseline_scores(
                    repeats, survival_model, dataset, target_column, tte_column, False, metrics_to_print
                )
                all_scores.update(baseline_results)
            except Exception as e:
                print(f"Error in real data baseline for {survival_model.name()}: {e}")
                downstream_metrics = ["c_index", "brier_score"]
                model_name = survival_model.name()
                for metric in downstream_metrics:
                    all_scores[("real_data", model_name, metric)] = "none"
    
    for plugin in plugins:
        print(f"Evaluating plugin: {plugin}")
        # Compute statistical metrics once per plugin
        if plugin not in statistical_cache:
            try:
                statistical_cache[plugin] = print_statistical_metrics_scores(
                    repeats, plugin, dataset, target_column, tte_column, False, metrics_to_print, experiment
                )
            except Exception as e:
                print(f"Error in statistical metrics for {plugin}: {e}")
                partial_results = {}
                try:
                    metrics_to_run = [
                        "wasserstein_distance", "jensen_shannon_distance", "optimism", "km_divergence",
                        "sightedness", "km_mse", "greenwood_km_mse", "rmst_gap", "precision", "recall",
                        "alpha_precision", "beta_recall", "authenticity", "delta_precision_alpha",
                        "delta_coverage_beta", "density", "coverage", "shape_error_rate", "trend_error_rate", "dcr"
                    ]
                    for metric in metrics_to_run:
                        try:
                            partial_results[(plugin, "statistical", metric)] = "none"
                        except Exception:
                            partial_results[(plugin, "statistical", metric)] = "none"
                except Exception:
                    for metric in metrics_to_run:
                        partial_results[(plugin, "statistical", metric)] = "none"
                statistical_cache[plugin] = partial_results
        
        for survival_model in survival_models:
            print(f"    Evaluating model: {survival_model.name()}")

            try:
                model_results = print_model_performance_scores(
                    repeats, plugin, survival_model, dataset, target_column, tte_column, False, metrics_to_print, experiment
                )
                all_scores.update(model_results)
            except Exception as e:
                downstream_metrics = ["c_index", "brier_score"]
                model_name = survival_model.name()
                for metric in downstream_metrics:
                    all_scores[(plugin, model_name, metric)] = "none"
                print(f"Error for {plugin}, {model_name}: {e}")
            
            model_name = survival_model.name()
            for key, value in statistical_cache[plugin].items():
                if key[1] == "statistical":
                    new_key = (key[0], model_name, key[2])
                    all_scores[new_key] = value
    
    return all_scores


def print_metric_tables_pretty(metrics_dict, metrics_to_print=None):
    
    # Get unique lists
    all_metrics = sorted(set(k[2] for k in metrics_dict.keys()))
    gen_models  = sorted(set(k[0] for k in metrics_dict.keys()))
    surv_models = sorted(set(k[1] for k in metrics_dict.keys()))
    
    if metrics_to_print is not None:
        all_metrics = [m for m in all_metrics if m in metrics_to_print]
    
    km_metrics = [m for m in ["sightedness", "km_divergence", "optimism", "km_mse", "greenwood_km_mse", "rmst_gap", "ipcw_km_mse", "log_rank", "breslow", "tarone_ware"] if m in all_metrics]
    other_metrics = [m for m in all_metrics if m not in km_metrics and m not in ["c_index", "brier_score"]]
    downstream_metrics = [m for m in ["c_index", "brier_score"] if m in all_metrics]  # Model-dependent metrics
    
    if downstream_metrics:
        for metric in downstream_metrics:
            if metric not in all_metrics:
                continue
                
            cols = surv_models + ["avg_over_survival"]
            df_scores = pd.DataFrame(index=gen_models, columns=cols, dtype=object)

            for gen in gen_models:
                valid_means = []
                valid_stds = []
                for surv in surv_models:
                    if (gen, surv, metric) in metrics_dict and isinstance(metrics_dict[(gen, surv, metric)], tuple):
                        score, std = metrics_dict[(gen, surv, metric)]
                        df_scores.loc[gen, surv] = (score, std)
                        valid_means.append(score)
                        valid_stds.append(std)
                    else:  
                        df_scores.loc[gen, surv] = "none"

                if valid_means:
                    means = np.array(valid_means)
                    
                    avg_mean = float(means.mean())
                    avg_std = float(means.std(ddof=0))
                    
                    df_scores.loc[gen, "avg_over_survival"] = (avg_mean, avg_std)
                else:
                    df_scores.loc[gen, "avg_over_survival"] = "none"

            df_display = df_scores.applymap(lambda x: "none" if (x == "none" or pd.isna(x)) else f"{x[0]:.4f} ± {x[1]:.4f}")

            def row_style(row):
                row_name = row.name
                styles = []
                for s in surv_models:
                    styles.append("")
                
                if df_scores.loc[row_name, "avg_over_survival"] != "none":
                    avg_values = [df_scores.loc[g, "avg_over_survival"] for g in gen_models 
                                 if df_scores.loc[g, "avg_over_survival"] != "none"]
                    if avg_values:
                        current_avg = df_scores.loc[row_name, "avg_over_survival"][0]
                        
                        if metric in ["c_index"]:
                            # Higher is better for C-index
                            best_val = max(v[0] for v in avg_values)
                            highlight_avg = "font-weight: bold" if current_avg == best_val else ""
                        elif metric in ["brier_score"]:
                            # Lower is better for Brier score
                            best_val = min(v[0] for v in avg_values)
                            highlight_avg = "font-weight: bold" if current_avg == best_val else ""
                        else:
                            highlight_avg = ""
                    else:
                        highlight_avg = ""
                else:
                    highlight_avg = ""
                
                styles.append(highlight_avg)
                return styles

            styler = df_display.style.apply(row_style, axis=1)
            styler.set_caption(f"{metric} (Survival Model Performance)").set_table_styles(
                [{'selector': 'caption',
                  'props': [('font-size', '16px'), ('font-weight', 'bold')]}]
            )

            display(styler)
    
    if km_metrics:
        
        km_gen_models = [g for g in gen_models if g != "real_data"]
        
        surv_df = pd.DataFrame(index=km_gen_models, columns=km_metrics, dtype=object)
        surv_df[:] = "none"
        
        for metric in km_metrics:
            if metric not in all_metrics:
                continue
            for gen in km_gen_models:
    
                # Take value from any survival model (they should all be the same)
                for surv in surv_models:
                    if (gen, surv, metric) in metrics_dict:
                        val = metrics_dict[(gen, surv, metric)]
                        if isinstance(val, tuple) and len(val) == 2:
                            score, std = val
                            surv_df.loc[gen, metric] = (score, std)
                        else:
                            surv_df.loc[gen, metric] = val
                        break  # Only need one since they're all the same
        
        def highlight_best_surv(val, col_values, metric_name):
            if val == "none":
                return ""
            score = val[0]
            valid_values = [v for v in col_values if v != "none"]
            if not valid_values:
                return ""
            
            metric_lower = metric_name.lower()
            
            if metric_lower in ["optimism", "sightedness"]:
                # Closest to 0 is best (can be positive or negative)
                best_val = min(valid_values, key=lambda v: abs(v[0]))[0]
                return "font-weight: bold" if score == best_val else ""
            elif metric_lower in ["km_divergence", "km_mse", "greenwood_km_mse", "rmst_gap", "log_rank", "breslow", "tarone_ware", "ipcw_km_mse"]:
                # Lower is better (always positive, closer to 0 is better)
                best_val = min(v[0] for v in valid_values)
                return "font-weight: bold" if score == best_val else ""
            else:
                # Default: lower is better
                best_val = min(v[0] for v in valid_values)
                return "font-weight: bold" if score == best_val else ""

        surv_display = surv_df.applymap(lambda x: "none" if (x == "none" or pd.isna(x)) else f"{x[0]:.4f} ± {x[1]:.4f}")

        def col_style_surv(col):
            col_name = col.name
            styles = []
            for gen in km_gen_models:
                if surv_df.loc[gen, col_name] != "none":
                    col_values = [surv_df.loc[g, col_name] for g in km_gen_models if surv_df.loc[g, col_name] != "none"]
                    styles.append(highlight_best_surv(surv_df.loc[gen, col_name], col_values, col_name))
                else:
                    styles.append("")
            return styles

        surv_styler = surv_display.style.apply(col_style_surv, axis=0)
        surv_styler.set_caption("KM Metrics").set_table_styles(
            [{'selector': 'caption',
              'props': [('font-size', '16px'), ('font-weight', 'bold')]}]
        )

        display(surv_styler)
    
    if other_metrics:
        
        other_gen_models = [g for g in gen_models if g != "real_data"]
        
        other_df = pd.DataFrame(index=other_gen_models, columns=other_metrics, dtype=object)
        
        for metric in other_metrics:
            for gen in other_gen_models:
                for surv in surv_models:
                    if (gen, surv, metric) in metrics_dict:
                        val = metrics_dict[(gen, surv, metric)]
                        if isinstance(val, tuple) and len(val) == 2:
                            score, std = val
                            other_df.loc[gen, metric] = (score, std)
                        else:
                            other_df.loc[gen, metric] = val
                        break  # Only need one since they're all the same
        
        # Best-value logic for other metrics
        def highlight_best_other(val, col_values, metric_name):
            if val == "none":
                return ""
            score = val[0]
            valid_values = [v for v in col_values if v != "none"]
            if not valid_values:
                return ""
            
            metric_lower = metric_name.lower()
            
            if metric_lower in ["dcr"]:
                # DCR: closer to 0.5 is better (0.5 = no copying)
                target = 0.5
                best_val = min(valid_values, key=lambda x: abs(x[0] - target))[0]
                return "font-weight: bold" if abs(score - target) == abs(best_val - target) else ""
            elif metric_lower in ["coverage", "precision", "recall", "density", "alpha_precision", "beta_recall", "authenticity"]:
                # Higher is better
                best_val = max(v[0] for v in valid_values)
                return "font-weight: bold" if score == best_val else ""
            elif metric_lower in ["jensen_shannon_distance", "shape_error_rate", "trend_error_rate", "wasserstein_distance"]:
                # Lower is better (closer to 0)
                best_val = min(v[0] for v in valid_values)
                return "font-weight: bold" if score == best_val else ""
            elif "delta_precision_alpha" in metric_lower or "delta_coverage_beta" in metric_lower:
                # Higher is better for delta metrics
                best_val = max(v[0] for v in valid_values)
                return "font-weight: bold" if score == best_val else ""
            else:
                # Default: lower is better
                best_val = min(v[0] for v in valid_values)
                return "font-weight: bold" if score == best_val else ""

        other_display = other_df.applymap(lambda x: "none" if (x == "none" or pd.isna(x)) else f"{x[0]:.4f} ± {x[1]:.4f}")

        def col_style_other(col):
            col_name = col.name
            styles = []
            for gen in other_gen_models:
                if other_df.loc[gen, col_name] != "none":
                    col_values = [other_df.loc[g, col_name] for g in other_gen_models if other_df.loc[g, col_name] != "none"]
                    styles.append(highlight_best_other(other_df.loc[gen, col_name], col_values, col_name))
                else:
                    styles.append("")
            return styles

        other_styler = other_display.style.apply(col_style_other, axis=0)
        other_styler.set_caption("Other Metrics").set_table_styles(
            [{'selector': 'caption',
              'props': [('font-size', '16px'), ('font-weight', 'bold')]}]
        )

        display(other_styler)


def create_latex_table(
    metrics_dict, 
    selected_metrics: list = None, 
    selected_generators: list = None,
    selected_models: list = None,
    caption: str = "Evaluation Results",
    label: str = "tab:results",
    separate_tables: bool = True,
    metrics_to_print: list = None
):

    
    if metrics_to_print is None and selected_metrics is not None:
        metrics_to_print = selected_metrics
    
    filtered_dict = {}
    for key, value in metrics_dict.items():
        gen, model, metric = key
        
        if selected_generators and gen not in selected_generators:
            continue
        if selected_models and model not in selected_models:
            continue
        if metrics_to_print and metric not in metrics_to_print:
            continue
            
        filtered_dict[key] = value
    
    if not filtered_dict:
        return "No data matches the selection criteria."
    
    all_metrics = sorted(set(k[2] for k in filtered_dict.keys()))
    gen_models = sorted(set(k[0] for k in filtered_dict.keys()))
    surv_models = sorted(set(k[1] for k in filtered_dict.keys()))
    
    km_metrics = [m for m in all_metrics if m in ["sightedness", "km_divergence", "optimism", "km_mse", "greenwood_km_mse", "rmst_gap", "ipcw_km_mse", "log_rank", "breslow", "tarone_ware"]]
    downstream_metrics = [m for m in all_metrics if m in ["c_index", "brier_score"]]
    other_metrics = [m for m in all_metrics if m not in km_metrics and m not in downstream_metrics]
    
    latex_output = []
    
    if separate_tables and (downstream_metrics or km_metrics or other_metrics):
        
        if downstream_metrics:
            latex_output.append("% Downstream Task Performance")
            latex_output.append("\\begin{table}[htbp]")
            latex_output.append("\\centering")
            latex_output.append(f"\\caption{{{caption} - Downstream Task Performance}}")
            latex_output.append(f"\\label{{{label}_downstream}}")
            
            col_spec = "l" + "c" * len(surv_models)
            latex_output.append(f"\\begin{{tabular}}{{{col_spec}}}")
            latex_output.append("\\toprule")
            latex_output.append("Generator & " + " & ".join(surv_models) + " \\\\")
            latex_output.append("\\midrule")
            
            for metric in downstream_metrics:
                latex_output.append(f"\\multicolumn{{{len(surv_models)+1}}}{{c}}{{\\textbf{{{metric.upper()}}}}} \\\\")
                for gen in gen_models:
                    row_data = [gen]
                    for surv in surv_models:
                        if (gen, surv, metric) in filtered_dict:
                            score, std = filtered_dict[(gen, surv, metric)]
                            row_data.append(f"{score:.3f} ± {std:.3f}")
                        else:
                            row_data.append("--")
                    latex_output.append(" & ".join(row_data) + " \\\\")
                if metric != downstream_metrics[-1]:
                    latex_output.append("\\midrule")
            
            latex_output.append("\\bottomrule")
            latex_output.append("\\end{tabular}")
            latex_output.append("\\end{table}")
            latex_output.append("")
        
        if km_metrics:
            latex_output.append("% Survival Metrics")  
            latex_output.append("\\begin{table}[htbp]")
            latex_output.append("\\centering")
            latex_output.append(f"\\caption{{{caption} - Survival Metrics}}")
            latex_output.append(f"\\label{{{label}_survival}}")
            
            col_spec = "l" + "c" * len(km_metrics)
            latex_output.append(f"\\begin{{tabular}}{{{col_spec}}}")
            latex_output.append("\\toprule")
            latex_output.append("Generator & " + " & ".join(km_metrics) + " \\\\")
            latex_output.append("\\midrule")
            
            for gen in gen_models:
                row_data = [gen]
                for metric in km_metrics:
                    found_value = False
                    for surv in surv_models:
                        if (gen, surv, metric) in filtered_dict:
                            score, std = filtered_dict[(gen, surv, metric)]
                            row_data.append(f"{score:.3f} ± {std:.3f}")
                            found_value = True
                            break
                    if not found_value:
                        row_data.append("--")
                latex_output.append(" & ".join(row_data) + " \\\\")
            
            latex_output.append("\\bottomrule")
            latex_output.append("\\end{tabular}")
            latex_output.append("\\end{table}")
            latex_output.append("")
        
        if other_metrics:
            latex_output.append("% Other Fidelity Metrics")  
            latex_output.append("\\begin{table}[htbp]")
            latex_output.append("\\centering")
            latex_output.append(f"\\caption{{{caption} - Other Fidelity Metrics}}")
            latex_output.append(f"\\label{{{label}_other}}")
            
            col_spec = "l" + "c" * len(other_metrics)
            latex_output.append(f"\\begin{{tabular}}{{{col_spec}}}")
            latex_output.append("\\toprule")
            latex_output.append("Generator & " + " & ".join(other_metrics) + " \\\\")
            latex_output.append("\\midrule")
            
            for gen in gen_models:
                row_data = [gen]
                for metric in other_metrics:
                    found_value = False
                    for surv in surv_models:
                        if (gen, surv, metric) in filtered_dict:
                            score, std = filtered_dict[(gen, surv, metric)]
                            row_data.append(f"{score:.3f} ± {std:.3f}")
                            found_value = True
                            break
                    if not found_value:
                        row_data.append("--")
                latex_output.append(" & ".join(row_data) + " \\\\")
            
            latex_output.append("\\bottomrule")
            latex_output.append("\\end{tabular}")
            latex_output.append("\\end{table}")
            latex_output.append("")
    
    else:
        for metric in all_metrics:
            latex_output.append("\\begin{table}[htbp]")
            latex_output.append("\\centering")
            latex_output.append(f"\\caption{{{caption} - {metric}}}")
            latex_output.append(f"\\label{{{label}_{metric}}}")
            
            col_spec = "l" + "c" * len(surv_models)
            latex_output.append(f"\\begin{{tabular}}{{{col_spec}}}")
            latex_output.append("\\toprule")
            latex_output.append("Generator & " + " & ".join(surv_models) + " \\\\")
            latex_output.append("\\midrule")
            
            for gen in gen_models:
                row_data = [gen]
                for surv in surv_models:
                    if (gen, surv, metric) in filtered_dict:
                        score, std = filtered_dict[(gen, surv, metric)]
                        row_data.append(f"{score:.3f} ± {std:.3f}")
                    else:
                        row_data.append("--")
                
                latex_output.append(" & ".join(row_data) + " \\\\")
            
            latex_output.append("\\bottomrule")
            latex_output.append("\\end{tabular}")
            latex_output.append("\\end{table}")
            latex_output.append("")
    
    return "\n".join(latex_output)


