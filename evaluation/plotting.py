import math
import umap
import matplotlib
import matplotlib.pyplot as plt
import warnings
import umap.plot
import pandas as pd
import numpy as np

import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.manifold import TSNE
from scipy.spatial.distance import jensenshannon
from lifelines import KaplanMeierFitter
from scipy.stats import pearsonr, spearmanr, gaussian_kde
from typing import List, Optional

if not hasattr(plt, "register_cmap"):
    plt.register_cmap = lambda name=None, cmap=None: matplotlib.colormaps.register(cmap, name=name)


def unpack(df, target_column, time_to_event_column):
    X = df.drop(columns=[target_column, time_to_event_column])
    T = df[time_to_event_column]
    E = df[target_column]
    return X, T, E

def plot_umap_tsne_real_syn(tsne, title, real_data_name, syn_data_name, target_column, tte_column, add_real):
    warnings.filterwarnings("ignore", category=UserWarning)
    
    real_dataframe = pd.read_csv(real_data_name)
    syn_dataframe = pd.read_csv(syn_data_name)

    real_covariates = real_dataframe.drop(columns=[target_column, tte_column])
    syn_covariates = syn_dataframe.drop(columns=[target_column, tte_column])

    real_covariate_array = real_covariates.to_numpy()
    syn_covariate_array = syn_covariates.to_numpy()

    if add_real:

        combined = np.vstack([real_covariate_array, syn_covariate_array])
        labels = np.array(["Real"]*len(real_covariate_array) + ["Synthetic"] * len(syn_covariate_array))

        if tsne:
            syn_mapper = TSNE(n_components=2, random_state=42, perplexity=30)
        else:
            syn_mapper = umap.UMAP(random_state=42)

        embedding = syn_mapper.fit_transform(combined)

        fig, axes = plt.subplots(1, 1, figsize=(5, 4))
        fig.suptitle(title,fontsize=14)


        for label, color in [("Real", "0.85"), ("Synthetic", "#555879")]:
            mask = labels == label
            plt.scatter(embedding[mask, 0], 
                        embedding[mask, 1], 
                        c=color, 
                        label=label, 
                        alpha=0.7, 
                        s=5)
        
        plt.legend()


    else:
            
        if tsne:
            mapper = TSNE(n_components=2, random_state=42, perplexity=30)
            combined = np.vstack([real_covariate_array, syn_covariate_array])
            embedding = mapper.fit_transform(combined)
            
            real_emb = embedding[:len(real_covariate_array)]
            syn_emb  = embedding[len(real_covariate_array):]
        else:
            mapper = umap.UMAP(random_state=42)

            real_emb = mapper.fit_transform(real_covariate_array)
            syn_emb = mapper.transform(syn_covariate_array)

        fig, axes = plt.subplots(1, 2, figsize=(2*5, 1*4), sharex=True, sharey=True)
        fig.suptitle(title,fontsize=14)


        axes[0].scatter(real_emb[:,0], real_emb[:,1], s=5, c="#98A1BC")
        axes[0].set_title("real data")

        axes[1].scatter(syn_emb[:,0], syn_emb[:,1], s=5, c="#555879")
        axes[1].set_title("syn data")

    plt.tight_layout()
    plt.show()


def plot_umap_tsne_multiple_repeats(path, tsne, title, real_data_name, syn_data_names, target_column, tte_column, add_real):
    warnings.filterwarnings("ignore", category=UserWarning)

    real_dataframe = pd.read_csv(real_data_name)
    real_covariates = real_dataframe.drop(columns=[target_column, tte_column])
    real_covariate_array = real_covariates.to_numpy()


    rows = math.ceil(len(syn_data_names)/3)
    fig, axes = plt.subplots(rows, 3, figsize=(3*5, 4*rows), sharex=True, sharey=True)

    fig.suptitle(title, fontsize=14)
    axes = axes.flatten()

    if add_real:
        # Load all synthetic arrays first
        syn_arrays = []
        for syn_name in syn_data_names:
            df = pd.read_csv(syn_name)
            syn_arrays.append(df.drop(columns=[target_column, tte_column]).to_numpy())

        # Stack real + all syn
        lengths = [len(real_covariate_array)] + [len(a) for a in syn_arrays]
        combined = np.vstack([real_covariate_array, *syn_arrays])

        # Fit once
        if tsne=="tsne":
            mapper = TSNE(n_components=2, random_state=42, perplexity=30)
            combined_emb = mapper.fit_transform(combined)
        else:
            mapper = umap.UMAP(random_state=42)
            combined_emb = mapper.fit_transform(combined)

        # Split back
        idx = 0
        real_n = lengths[0]
        real_emb = combined_emb[idx:idx+real_n]; idx += real_n

        for i, syn_n in enumerate(lengths[1:]):
            ax = axes[i]
            syn_emb = combined_emb[idx:idx+syn_n]; idx += syn_n

            # plot real + this syn (or just syn if you prefer)
            ax.scatter(real_emb[:,0], real_emb[:,1], s=5, c="#98A1BC", alpha=0.5, zorder=0, label="Real")
            ax.scatter(syn_emb[:,0],  syn_emb[:,1],  s=5, c="#555879", alpha=0.8, zorder=1, label="Synthetic")
            ax.set_title(f"real vs. syn {i+1}")

        # hide extras
        for ax in axes[len(syn_arrays):]:
            ax.set_visible(False)

    

    else:
        all_arrays = [real_covariate_array]  # first element = real data
        for syn_name in syn_data_names:
            syn_df = pd.read_csv(syn_name)
            syn_arr = syn_df.drop(columns=[target_column, tte_column]).to_numpy()
            all_arrays.append(syn_arr)

        lengths = [len(arr) for arr in all_arrays]

        if tsne:
            mapper = TSNE(n_components=2, random_state=42, perplexity=30)
        else:
            mapper = umap.UMAP(random_state=42)

        combined = np.vstack(all_arrays)
        combined_emb = mapper.fit_transform(combined)

        embeddings = []
        idx = 0
        for n in lengths:
            embeddings.append(combined_emb[idx:idx+n])
            idx += n

        for i, emb in enumerate(embeddings):
            ax = axes[i]
            if i == 0:
                ax.scatter(emb[:, 0], emb[:, 1], c="#98A1BC", alpha=0.7, s=5, label="Real")
                ax.set_title("real")
            else:
                ax.scatter(emb[:, 0], emb[:, 1], c="#555879", alpha=0.7, s=5, label="Synthetic")
                ax.set_title(f"synthetic {i}")

        for ax in axes[len(embeddings):]:
            ax.set_visible(False)     
            
    for ax in axes:
        ax.tick_params(labelbottom=True, labelleft=True)
    
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")



def plot_km_single(
        ax,
        title,
        real_data_name: str = None,
        syn_data_name: str = None,
        target_column: str = None,
        tte_column: str = None,
        ci_show: bool = True,
        ci_alpha: float = 0.2,
        show_censors: bool = False,
        syn_label: str = None,
        xaxis_label: str = None,
        yaxis_label: str = None,
        show_title: bool = True,
):
    
    real_dataframe = pd.read_csv(real_data_name)
    syn_dataframe = pd.read_csv(syn_data_name)

    X_real, T_real, E_real = unpack(real_dataframe, target_column, tte_column)
    X_syn, T_syn, E_syn = unpack(syn_dataframe, target_column, tte_column)

    real_kmf = KaplanMeierFitter()
    real_kmf.fit(T_real, E_real, label="Real data")

    ax = real_kmf.plot(
        ax=ax, ci_show=ci_show, ci_alpha=ci_alpha, show_censors=show_censors, color="#882E72"
    )

    if syn_label is None:
        syn_label = "Synthetic data"

    syn_kmf = KaplanMeierFitter()
    syn_kmf.fit(T_syn, E_syn, label=syn_label)

    ax = syn_kmf.plot(
        ax=ax, ci_show=ci_show, ci_alpha=ci_alpha, show_censors=show_censors, color="#44aa99"
    )

    ax.axvline(T_real[E_real == 1].max(), color="#2A1458", linestyle="--")

    if show_title:
        ax.set_xlabel(title, horizontalalignment="center")
    else:
        ax.set_xlabel("Time-to-event", horizontalalignment="center")

    if yaxis_label is None:
        yaxis_label = "Temporal fidelity (Kaplan-Meier)"
    ax.set_ylabel(yaxis_label)

def plot_km_multiple(
    title,
    real_data_name,
    syn_data_names,
    target_column,
    tte_column,
    ci_show=True,
    ci_alpha=0.2,
    show_censors=False,
    xaxis_label=None,
    yaxis_label=None,
    show_title=True
):
    n_plots = len(syn_data_names)
    cols = 3
    rows = math.ceil(n_plots / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4), sharex=True, sharey=True)
    axes = axes.flatten()

    for i, syn_data_name in enumerate(syn_data_names):
        plot_km_single(
            ax=axes[i],
            title=title if show_title else "",
            real_data_name=real_data_name,
            syn_data_name=syn_data_name,
            target_column=target_column,
            tte_column=tte_column,
            ci_show=ci_show,
            ci_alpha=ci_alpha,
            show_censors=show_censors,
            syn_label=f"Synthetic data {i+1}",
            xaxis_label=xaxis_label,
            yaxis_label=yaxis_label,
            show_title=show_title
        )
        axes[i].set_title(f"Synthetic data {i+1}")

    for ax in axes[n_plots:]:
        ax.set_visible(False)

    for ax in axes:
        ax.tick_params(labelbottom=True, labelleft=True)

    fig.suptitle(title+"\n", fontsize=16)
    plt.tight_layout()
    plt.show()

def plot_umap_tsne_km_multiple_repeats(
    path, tsne, title, real_data_name, syn_data_names, target_column, tte_column, modelnames, 
    ci_show=True, ci_alpha=0.2, show_censors=False, y_min_km=None, y_max_km=None
):
    warnings.filterwarnings("ignore", category=UserWarning)

    real_df = pd.read_csv(real_data_name)
    real_cov = real_df.drop(columns=[target_column, tte_column]).to_numpy()

    syn_dfs = [pd.read_csv(p) for p in syn_data_names]
    syn_covs = [df.drop(columns=[target_column, tte_column]).to_numpy() for df in syn_dfs]

    lengths = [len(real_cov)] + [len(a) for a in syn_covs]
    combined = np.vstack([real_cov, *syn_covs])

    if tsne:
        mapper = TSNE(n_components=2, random_state=42, perplexity=30)
    else:
        mapper = umap.UMAP(random_state=42)

    combined_emb = mapper.fit_transform(combined)

    idx = 0
    n_real = lengths[0]
    real_emb = combined_emb[idx:idx + n_real]; idx += n_real
    syn_embs = []
    for n in lengths[1:]:
        syn_embs.append(combined_emb[idx:idx + n])
        idx += n

    if y_min_km is None or y_max_km is None:
        X_real, T_real, E_real = unpack(real_df, target_column, tte_column)
        
        auto_y_min, auto_y_max = 1.0, 0.0
        for syn_df in syn_dfs:
            X_syn, T_syn, E_syn = unpack(syn_df, target_column, tte_column)
            
            real_kmf = KaplanMeierFitter()
            real_kmf.fit(T_real, E_real)
            
            syn_kmf = KaplanMeierFitter()
            syn_kmf.fit(T_syn, E_syn)
            
            real_survival = real_kmf.survival_function_.values.flatten()
            syn_survival = syn_kmf.survival_function_.values.flatten()
            
            auto_y_min = min(auto_y_min, real_survival.min(), syn_survival.min())
            auto_y_max = max(auto_y_max, real_survival.max(), syn_survival.max())
        
        y_range_km = auto_y_max - auto_y_min
        auto_y_min = max(0, auto_y_min - 0.05 * y_range_km)
        auto_y_max = min(1.05, auto_y_max + 0.05 * y_range_km)
        
        if y_min_km is None:
            y_min_km = auto_y_min
        if y_max_km is None:
            y_max_km = auto_y_max

    cols = 5
    blocks = math.ceil(len(syn_data_names) / cols)  # number of 2-row blocks
    rows = 2 * blocks

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 3.6), sharex=False, sharey=False)
    axes = axes.flatten()
    fig.suptitle(title, fontsize=14)

    def ax_pair(i):
        r = i // cols
        c = i % cols
        top_ax = axes[(2 * r) * cols + c]
        bot_ax = axes[(2 * r + 1) * cols + c]
        return top_ax, bot_ax

    for i, (syn_emb, syn_df) in enumerate(zip(syn_embs, syn_dfs)):
        ax_top, ax_bot = ax_pair(i)

        ax_top.scatter(syn_emb[:, 0],  syn_emb[:, 1],  s=6, c="#555879", alpha=0.9, zorder=1, label="Synthetic data")
        ax_top.scatter(real_emb[:, 0], real_emb[:, 1], s=6, c="#98A1BC", alpha=0.5, zorder=0, label="Real data")

        ax_top.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white", edgecolor="none")

        if modelnames is not None:
            ax_top.set_title(modelnames[i])
            ax_top.set_ylabel("Covariate diversity")
            ax_top.set_aspect('equal', 'box')
        else:
            ax_top.set_title(f"Synthetic data, repeat no. {i}")
            ax_top.set_ylabel("Covariate diversity")
            ax_top.set_aspect('equal', 'box')

        plot_km_single(
            ax=ax_bot,
            title="Days",  # x label text inside your function
            real_data_name=real_data_name,
            syn_data_name=syn_data_names[i],
            target_column=target_column,
            tte_column=tte_column,
            ci_show=ci_show,
            ci_alpha=ci_alpha,
            show_censors=show_censors,
            syn_label="Synthetic data",
            show_title=False
        )
        ax_bot.set_aspect('auto')
        ax_bot.set_title("")  # keep clean per-panel titles; KM already labels axes
        ax_bot.set_ylim(y_min_km, y_max_km)  # Set consistent y-axis limits
        ax_bot.set_ylabel("Temporal fidelity")
        
        tick_range = y_max_km - y_min_km
        if tick_range <= 0.5:
            tick_step = 0.1
        elif tick_range <= 1.0:
            tick_step = 0.2
        else:
            tick_step = 0.25
            
        tick_start = np.ceil(y_min_km / tick_step) * tick_step
        tick_end = np.floor(y_max_km / tick_step) * tick_step + tick_step
        y_ticks = np.arange(tick_start, tick_end, tick_step)
        
        y_ticks = y_ticks[(y_ticks >= y_min_km) & (y_ticks <= y_max_km)]
        
        ax_bot.set_yticks(y_ticks)
        ax_bot.set_yticklabels([f"{tick:.1f}" for tick in y_ticks])

    used_cells = 2 * len(syn_data_names)
    for ax in axes[used_cells:]:
        ax.set_visible(False)

    first_top_ax, _ = ax_pair(0)
    handles, labels = first_top_ax.get_legend_handles_labels()

    for ax in axes[:used_cells]:
        ax.tick_params(labelbottom=True, labelleft=True)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(path, dpi=500, bbox_inches="tight")


def plot_umap_tsne_km_multiple_methods(
    path, tsne, title, real_data_name, syn_data_names, target_column, tte_column, modelnames, 
    ci_show=True, ci_alpha=0.2, show_censors=False, y_min_km=None, y_max_km=None
):
    warnings.filterwarnings("ignore", category=UserWarning)

    real_df = pd.read_csv(real_data_name)
    real_cov = real_df.drop(columns=[target_column, tte_column]).to_numpy()

    syn_dfs = [pd.read_csv(p) for p in syn_data_names]
    syn_covs = [df.drop(columns=[target_column, tte_column]).to_numpy() for df in syn_dfs]

    lengths = [len(real_cov)] + [len(a) for a in syn_covs]
    combined = np.vstack([real_cov, *syn_covs])

    if tsne:
        mapper = TSNE(n_components=2, random_state=42, perplexity=30)
    else:
        mapper = umap.UMAP(random_state=42)

    combined_emb = mapper.fit_transform(combined)

    idx = 0
    n_real = lengths[0]
    real_emb = combined_emb[idx:idx + n_real]; idx += n_real
    syn_embs = []
    for n in lengths[1:]:
        syn_embs.append(combined_emb[idx:idx + n])
        idx += n

    if y_min_km is None or y_max_km is None:
        X_real, T_real, E_real = unpack(real_df, target_column, tte_column)
        
        auto_y_min, auto_y_max = 1.0, 0.0
        for syn_df in syn_dfs:
            X_syn, T_syn, E_syn = unpack(syn_df, target_column, tte_column)
            
            real_kmf = KaplanMeierFitter()
            real_kmf.fit(T_real, E_real)
            
            syn_kmf = KaplanMeierFitter()
            syn_kmf.fit(T_syn, E_syn)
            
            real_survival = real_kmf.survival_function_.values.flatten()
            syn_survival = syn_kmf.survival_function_.values.flatten()
            
            auto_y_min = min(auto_y_min, real_survival.min(), syn_survival.min())
            auto_y_max = max(auto_y_max, real_survival.max(), syn_survival.max())
        
        y_range_km = auto_y_max - auto_y_min
        auto_y_min = max(0, auto_y_min - 0.05 * y_range_km)
        auto_y_max = min(1.05, auto_y_max + 0.05 * y_range_km)
        
        if y_min_km is None:
            y_min_km = auto_y_min
        if y_max_km is None:
            y_max_km = auto_y_max

    cols = 5
    blocks = math.ceil(len(syn_data_names) / cols)  # number of 2-row blocks
    rows = 2 * blocks

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 3.6), sharex=False, sharey=False)
    axes = axes.flatten()
    fig.suptitle(title, fontsize=14)

    def ax_pair(i):
        r = i // cols
        c = i % cols
        top_ax = axes[(2 * r) * cols + c]
        bot_ax = axes[(2 * r + 1) * cols + c]
        return top_ax, bot_ax

    for i, (syn_emb, syn_df) in enumerate(zip(syn_embs, syn_dfs)):
        ax_top, ax_bot = ax_pair(i)

        ax_top.scatter(real_emb[:, 0], real_emb[:, 1], s=6, c="#882E72", alpha=0.5, zorder=0, label="Real data")
        ax_top.scatter(syn_emb[:, 0],  syn_emb[:, 1],  s=6, c="#44aa99", alpha=0.9, zorder=1, label="Synthetic data")

        ax_top.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white", edgecolor="none")

        if modelnames is not None:
            ax_top.set_title(modelnames[i])
            ax_top.set_ylabel("Covariate diversity")
            ax_top.set_aspect('equal', 'box')
        else:
            ax_top.set_title(f"Synthetic data, repeat no. {i}")
            ax_top.set_ylabel("Covariate diversity")
            ax_top.set_aspect('equal', 'box')

        plot_km_single(
            ax=ax_bot,
            title="Days",  # x label text inside your function
            real_data_name=real_data_name,
            syn_data_name=syn_data_names[i],
            target_column=target_column,
            tte_column=tte_column,
            ci_show=ci_show,
            ci_alpha=ci_alpha,
            show_censors=show_censors,
            syn_label="Synthetic data",
            show_title=False
        )
        ax_bot.set_aspect('auto')
        ax_bot.set_title("")  # keep clean per-panel titles; KM already labels axes
        ax_bot.set_ylim(y_min_km, y_max_km)  # Set consistent y-axis limits
        ax_bot.set_ylabel("Temporal fidelity")
        
        tick_range = y_max_km - y_min_km
        if tick_range <= 0.5:
            tick_step = 0.1
        elif tick_range <= 1.0:
            tick_step = 0.2
        else:
            tick_step = 0.25
            
        tick_start = np.ceil(y_min_km / tick_step) * tick_step
        tick_end = np.floor(y_max_km / tick_step) * tick_step + tick_step
        y_ticks = np.arange(tick_start, tick_end, tick_step)
        
        y_ticks = y_ticks[(y_ticks >= y_min_km) & (y_ticks <= y_max_km)]
        
        ax_bot.set_yticks(y_ticks)
        ax_bot.set_yticklabels([f"{tick:.1f}" for tick in y_ticks])

    used_cells = 2 * len(syn_data_names)
    for ax in axes[used_cells:]:
        ax.set_visible(False)

    first_top_ax, _ = ax_pair(0)
    handles, labels = first_top_ax.get_legend_handles_labels()

    for ax in axes[:used_cells]:
        ax.tick_params(labelbottom=True, labelleft=True)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(path, dpi=500, bbox_inches="tight")


def calculate_jensen_shannon_distance(real_data, syn_data, target_column, tte_column, n_bins=50):

    real_cov = real_data.drop(columns=[target_column, tte_column])
    syn_cov = syn_data.drop(columns=[target_column, tte_column])
    
    js_distances = []
    
    for col in real_cov.columns:
        real_values = real_cov[col].values
        syn_values = syn_cov[col].values
        
        min_val = min(real_values.min(), syn_values.min())
        max_val = max(real_values.max(), syn_values.max())
        
        bins = np.linspace(min_val, max_val, n_bins + 1)
        
        real_hist, _ = np.histogram(real_values, bins=bins, density=True)
        syn_hist, _ = np.histogram(syn_values, bins=bins, density=True)
        
        real_hist = real_hist / real_hist.sum()
        syn_hist = syn_hist / syn_hist.sum()
        
        epsilon = 1e-10
        real_hist = real_hist + epsilon
        syn_hist = syn_hist + epsilon
        
        real_hist = real_hist / real_hist.sum()
        syn_hist = syn_hist / syn_hist.sum()
        
        js_dist = jensenshannon(real_hist, syn_hist)
        js_distances.append(js_dist)
    
    return np.mean(js_distances)


def plot_umap_tsne_km_six_methods(
    path, tsne, title, real_data_name, syn_data_names, target_column, tte_column, method_names, 
    ci_show=True, ci_alpha=0.2, show_censors=False, y_min_km=None, y_max_km=None
):
    warnings.filterwarnings("ignore", category=UserWarning)

    if len(syn_data_names) != 6 or len(method_names) != 6:
        raise ValueError("This function requires exactly 6 synthetic datasets and 6 method names")

    real_df = pd.read_csv(real_data_name)
    real_cov = real_df.drop(columns=[target_column, tte_column]).to_numpy()

    syn_dfs = [pd.read_csv(p) for p in syn_data_names]
    syn_covs = [df.drop(columns=[target_column, tte_column]).to_numpy() for df in syn_dfs]

    lengths = [len(real_cov)] + [len(a) for a in syn_covs]
    combined = np.vstack([real_cov, *syn_covs])

    if tsne:
        mapper = TSNE(n_components=2, random_state=42, perplexity=30)
    else:
        mapper = umap.UMAP(random_state=42)

    combined_emb = mapper.fit_transform(combined)

    idx = 0
    n_real = lengths[0]
    real_emb = combined_emb[idx:idx + n_real]
    idx += n_real
    syn_embs = []
    for n in lengths[1:]:
        syn_embs.append(combined_emb[idx:idx + n])
        idx += n

    if y_min_km is None or y_max_km is None:
        X_real, T_real, E_real = unpack(real_df, target_column, tte_column)
        
        auto_y_min, auto_y_max = 1.0, 0.0
        for syn_df in syn_dfs:
            X_syn, T_syn, E_syn = unpack(syn_df, target_column, tte_column)
            
            real_kmf = KaplanMeierFitter()
            real_kmf.fit(T_real, E_real)
            
            syn_kmf = KaplanMeierFitter()
            syn_kmf.fit(T_syn, E_syn)
            
            real_survival = real_kmf.survival_function_.values.flatten()
            syn_survival = syn_kmf.survival_function_.values.flatten()
            
            auto_y_min = min(auto_y_min, real_survival.min(), syn_survival.min())
            auto_y_max = max(auto_y_max, real_survival.max(), syn_survival.max())
        
        y_range_km = auto_y_max - auto_y_min
        auto_y_min = max(0, auto_y_min - 0.05 * y_range_km)
        auto_y_max = min(1.05, auto_y_max + 0.05 * y_range_km)
        
        if y_min_km is None:
            y_min_km = auto_y_min
        if y_max_km is None:
            y_max_km = auto_y_max

    cols = 3
    rows = 4
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 3.6), sharex=False, sharey=False)

    def ax_pair(i):
        block = i // 3  # 0 for first 3, 1 for second 3
        col = i % 3
        top_ax = axes[block * 2, col]      # row 0 or 2
        bot_ax = axes[block * 2 + 1, col]  # row 1 or 3
        return top_ax, bot_ax

    for i, (syn_emb, syn_df, method_name) in enumerate(zip(syn_embs, syn_dfs, method_names)):
        ax_top, ax_bot = ax_pair(i)

        ax_top.scatter(real_emb[:, 0], real_emb[:, 1], s=6, c="#882E72", alpha=0.5, zorder=0, label="Real data")
        ax_top.scatter(syn_emb[:, 0],  syn_emb[:, 1],  s=6, c="#44aa99", alpha=0.9, zorder=1, label="Synthetic data")

        if i == 0:  # Only show legend on first plot
            ax_top.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white", edgecolor="none")

        ax_top.set_title(method_name, fontsize=12)
        ax_top.set_ylabel("Covariate diversity")
        ax_top.set_aspect('equal', 'box')

        plot_km_single(
            ax=ax_bot,
            title="Time-to-event",
            real_data_name=real_data_name,
            syn_data_name=syn_data_names[i],
            target_column=target_column,
            tte_column=tte_column,
            ci_show=ci_show,
            ci_alpha=ci_alpha,
            show_censors=show_censors,
            syn_label="Synthetic data",
            show_title=False
        )
        if i != 0:
            ax_bot.get_legend().remove()
        if i == 0:
            ax_bot.legend(loc="best", fontsize=8, frameon=True, facecolor="white", edgecolor="none")
   
        ax_bot.set_aspect('auto')
        ax_bot.set_title("")
        ax_bot.set_ylim(y_min_km, y_max_km)
        ax_bot.set_ylabel("Temporal fidelity")
        
        tick_range = y_max_km - y_min_km
        if tick_range <= 0.5:
            tick_step = 0.1
        elif tick_range <= 1.0:
            tick_step = 0.2
        else:
            tick_step = 0.25
            
        tick_start = np.ceil(y_min_km / tick_step) * tick_step
        tick_end = np.floor(y_max_km / tick_step) * tick_step + tick_step
        y_ticks = np.arange(tick_start, tick_end, tick_step)
        
        y_ticks = y_ticks[(y_ticks >= y_min_km) & (y_ticks <= y_max_km)]
        
        ax_bot.set_yticks(y_ticks)
        ax_bot.set_yticklabels([f"{tick:.1f}" for tick in y_ticks])

    for ax in axes.flatten():
        ax.tick_params(labelbottom=True, labelleft=True)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(path, dpi=500, bbox_inches="tight")


def plot_umap_tsne_js_six_methods(
    path, tsne, title, real_data_name, syn_data_names, target_column, tte_column, method_names
):
    warnings.filterwarnings("ignore", category=UserWarning)

    if len(syn_data_names) != 6 or len(method_names) != 6:
        raise ValueError("This function requires exactly 6 synthetic datasets and 6 method names")

    real_df = pd.read_csv(real_data_name)
    real_cov = real_df.drop(columns=[target_column, tte_column]).to_numpy()

    syn_dfs = [pd.read_csv(p) for p in syn_data_names]
    syn_covs = [df.drop(columns=[target_column, tte_column]).to_numpy() for df in syn_dfs]

    js_distances = []
    for syn_df in syn_dfs:
        js_dist = calculate_jensen_shannon_distance(real_df, syn_df, target_column, tte_column)
        js_distances.append(js_dist)

    lengths = [len(real_cov)] + [len(a) for a in syn_covs]
    combined = np.vstack([real_cov, *syn_covs])

    if tsne:
        mapper = TSNE(n_components=2, random_state=42, perplexity=30)
    else:
        mapper = umap.UMAP(random_state=42)

    combined_emb = mapper.fit_transform(combined)

    idx = 0
    n_real = lengths[0]
    real_emb = combined_emb[idx:idx + n_real]
    idx += n_real
    syn_embs = []
    for n in lengths[1:]:
        syn_embs.append(combined_emb[idx:idx + n])
        idx += n

    cols = 3
    rows = 2
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 5), sharex=False, sharey=False)

    for i, (syn_emb, method_name, js_dist) in enumerate(zip(syn_embs, method_names, js_distances)):
        row = i // 3
        col = i % 3
        ax = axes[row, col]

        ax.scatter(real_emb[:, 0], real_emb[:, 1], s=6, c="#882E72", alpha=0.5, zorder=0, label="Real data")
        ax.scatter(syn_emb[:, 0],  syn_emb[:, 1],  s=6, c="#44aa99", alpha=0.9, zorder=1, label="Synthetic data")

        if i == 0:  # Only show legend on first plot
            ax.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white", edgecolor="none")

        ax.set_title(method_name, fontsize=12, fontweight='bold')
        
        ax.text(0.05, 0.05, f"JS Distance: {js_dist:.3f}", 
                transform=ax.transAxes, ha='left', va='top', 
                fontsize=10, fontweight='bold', color='#2A1458')
        
        ax.set_ylabel("Covariate diversity")
        ax.set_aspect('equal', 'box')

    for ax in axes.flatten():
        ax.tick_params(labelbottom=True, labelleft=True)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(path, dpi=500, bbox_inches="tight")


def plot_continuous_features_comparison(
    real_data_path: str,
    syn_data_paths: List[str],
    method_names: List[str],
    continuous_features: List[str],
    seeds: List[int],
    target_column: str = "event",
    tte_column: str = "duration",
    savepath: Optional[str] = None,
    figsize_per_plot: tuple = (4, 3),
    bins: int = 30,
    alpha: float = 0.6
):
    warnings.filterwarnings("ignore")
    
    if len(continuous_features) != 2:
        raise ValueError("Please provide exactly 2 continuous features")
    
    if len(syn_data_paths) != len(method_names):
        raise ValueError("Number of synthetic data paths must match number of method names")
    
    real_df = pd.read_csv(real_data_path)
    
    n_methods = len(method_names)
    fig, axes = plt.subplots(2, n_methods, 
                            figsize=(figsize_per_plot[0] * n_methods, figsize_per_plot[1] * 2))
    
    if n_methods == 1:
        axes = axes.reshape(-1, 1)
    
    for feat_idx, feature in enumerate(continuous_features):
        for method_idx, (syn_path, method_name, seed) in enumerate(zip(syn_data_paths, method_names, seeds)):
            ax = axes[feat_idx, method_idx]
            
            syn_df = pd.read_csv(syn_path)
            
            real_values = real_df[feature].dropna()
            syn_values = syn_df[feature].dropna()
            
            ax.hist(real_values, bins=bins, alpha=alpha, color='#882E72', 
                   label='Real Data', density=True, edgecolor='black', linewidth=0.5)
            ax.hist(syn_values, bins=bins, alpha=alpha, color='#44aa99', 
                   label=method_name, density=True, edgecolor='black', linewidth=0.5)
            
            if feat_idx == 0:
                ax.set_title(f'{method_name}', fontsize=11, fontweight='bold')
            
            if method_idx == 0:
                ax.set_ylabel(f'{feature}\nDensity', fontsize=10)
            
            if feat_idx == 1:
                ax.set_xlabel('Value', fontsize=9)
            
            if feat_idx == 0 and method_idx == 0:
                ax.legend(loc='upper right', fontsize=8)
            
            ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {savepath}")
    
    plt.show()


def plot_discrete_features_comparison(
    real_data_path: str,
    syn_data_paths: List[str],
    method_names: List[str],
    discrete_features: List[str],
    seeds: List[int],
    target_column: str = "event",
    tte_column: str = "duration",
    savepath: Optional[str] = None,
    figsize_per_plot: tuple = (3.5, 3),
    alpha: float = 0.8
):
    warnings.filterwarnings("ignore")
    
    if len(discrete_features) != 4:
        raise ValueError("Please provide exactly 4 discrete features")
    
    if len(syn_data_paths) != len(method_names):
        raise ValueError("Number of synthetic data paths must match number of method names")
    
    real_df = pd.read_csv(real_data_path)
    
    fig, axes = plt.subplots(4, 1, figsize=(figsize_per_plot[0] * len(method_names), 
                                            figsize_per_plot[1] * 4))
    
    colors = ['#4472C4', '#5B9BD5', '#003f5c', '#58cad4', '#C55A11', '#843C0C']
    
    for feat_idx, feature in enumerate(discrete_features):
        ax = axes[feat_idx]
        
        real_counts = real_df[feature].value_counts().sort_index()
        real_proportions = real_counts / len(real_df)
        categories = sorted(real_df[feature].unique())
        
        n_methods = len(method_names) + 1  # +1 for real data
        bar_width = 0.8 / n_methods
        x_positions = np.arange(len(categories))
        
        ax.bar(x_positions - (n_methods - 1) * bar_width / 2, 
               [real_proportions.get(cat, 0) for cat in categories],
               bar_width, label='Real Data', color='#882E72', alpha=alpha, edgecolor='black', linewidth=0.5)
        
        for method_idx, (syn_path, method_name) in enumerate(zip(syn_data_paths, method_names)):
            syn_df = pd.read_csv(syn_path)
            syn_counts = syn_df[feature].value_counts().sort_index()
            syn_proportions = syn_counts / len(syn_df)
            
            offset = (method_idx + 1 - (n_methods - 1) / 2) * bar_width
            ax.bar(x_positions + offset,
                   [syn_proportions.get(cat, 0) for cat in categories],
                   bar_width, label=method_name, color=colors[method_idx % len(colors)], 
                   alpha=alpha, edgecolor='black', linewidth=0.5)
        
        ax.set_ylabel('Proportion', fontsize=10)
        ax.set_title(f'{feature}', fontsize=11, fontweight='bold')
        ax.set_xticks(x_positions)
        ax.set_xticklabels(categories, rotation=45, ha='right')
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        
        if feat_idx == 0:
            ax.legend(loc='upper right', fontsize=8, ncol=min(3, n_methods))
    
    plt.tight_layout()
    
    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {savepath}")
    
    plt.show()


def plot_all_features_histogram_style(
    real_data_path: str,
    syn_data_paths: List[str],
    method_names: List[str],
    continuous_features: List[str],
    discrete_features: List[str],
    seeds: List[int],
    target_column: str = "event",
    tte_column: str = "duration",
    savepath: Optional[str] = None,
    figsize_per_plot: tuple = (4, 3),
    bins: int = 30,
    alpha: float = 0.6
):
    warnings.filterwarnings("ignore")
    
    if len(syn_data_paths) != len(method_names):
        raise ValueError("Number of synthetic data paths must match number of method names")
    
    real_df = pd.read_csv(real_data_path)
    
    all_features = continuous_features + discrete_features
    n_features = len(all_features)
    n_methods = len(method_names)
    
    fig, axes = plt.subplots(n_features, n_methods, 
                            figsize=(figsize_per_plot[0] * n_methods, figsize_per_plot[1] * n_features))
    
    if n_features == 1 and n_methods == 1:
        axes = np.array([[axes]])
    elif n_features == 1:
        axes = axes.reshape(1, -1)
    elif n_methods == 1:
        axes = axes.reshape(-1, 1)
    
    for feat_idx, feature in enumerate(all_features):
        is_continuous = feature in continuous_features
        
        real_values = real_df[feature].dropna()
        
        if is_continuous:
            bin_edges = np.histogram_bin_edges(real_values, bins=bins)
        else:
            unique_vals = sorted(real_values.unique())
            if len(unique_vals) > 1:
                step = (unique_vals[-1] - unique_vals[0]) / (len(unique_vals) - 1)
                bin_edges = np.arange(unique_vals[0] - step/2, unique_vals[-1] + step, step)
            else:
                bin_edges = [unique_vals[0] - 0.5, unique_vals[0] + 0.5]
        
        for method_idx, (syn_path, method_name, seed) in enumerate(zip(syn_data_paths, method_names, seeds)):
            ax = axes[feat_idx, method_idx]
            
            syn_df = pd.read_csv(syn_path)
            syn_values = syn_df[feature].dropna()
            
            ax.hist(real_values, bins=bin_edges, alpha=alpha, color='#882E72', 
                   label='Real Data', density=True, edgecolor='black', linewidth=0.5)
            ax.hist(syn_values, bins=bin_edges, alpha=alpha, color='#44aa99', 
                   label=method_name, density=True, edgecolor='black', linewidth=0.5)
            
            if feat_idx == 0:
                ax.set_title(f'{method_name}', fontsize=11, fontweight='bold')
            
            if method_idx == 0:
                ax.set_ylabel(f'{feature}', fontsize=10)
            
            if feat_idx == n_features - 1:
                ax.set_xlabel('Value', fontsize=9)
            
            if feat_idx == 0 and method_idx == 0:
                ax.legend(loc='upper right', fontsize=8)
            
            ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {savepath}")
    
    plt.show()


def plot_correlation_heatmap(
    real_data_path: str,
    syn_data_paths: List[str],
    method_names: List[str],
    seeds: List[int],
    features: Optional[List[str]] = None,
    target_column: str = "event",
    tte_column: str = "duration",
    correlation_method: str = "pearson",
    savepath: Optional[str] = None,
    figsize: tuple = (18, 5),
    cmap: str = "RdBu_r",
    vmin: float = -1.0,
    vmax: float = 1.0
):
    warnings.filterwarnings("ignore")
    
    real_df = pd.read_csv(real_data_path)
    
    if features is None:
        features = [col for col in real_df.columns if col not in [target_column, tte_column]]
    
    real_data = real_df[features]
    
    if correlation_method == "pearson":
        real_corr = real_data.corr(method='pearson')
    elif correlation_method == "spearman":
        real_corr = real_data.corr(method='spearman')
    else:
        raise ValueError("correlation_method must be 'pearson' or 'spearman'")
    
    n_plots = len(syn_data_paths) + 1  # +1 for real data
    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    
    if n_plots == 1:
        axes = [axes]
    
    sns.heatmap(real_corr, annot=True, fmt='.2f', cmap=cmap, vmin=vmin, vmax=vmax,
                ax=axes[0], cbar_kws={'label': f'{correlation_method.capitalize()} Correlation'},
                square=True, linewidths=0.5)
    axes[0].set_title('Real Data', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('')
    axes[0].set_ylabel('')
    
    for idx, (syn_path, method_name, seed) in enumerate(zip(syn_data_paths, method_names, seeds)):
        syn_df = pd.read_csv(syn_path)
        syn_data = syn_df[features]
        
        if correlation_method == "pearson":
            syn_corr = syn_data.corr(method='pearson')
        else:
            syn_corr = syn_data.corr(method='spearman')
        
        sns.heatmap(syn_corr, annot=True, fmt='.2f', cmap=cmap, vmin=vmin, vmax=vmax,
                    ax=axes[idx + 1], 
                    cbar_kws={'label': f'{correlation_method.capitalize()} Correlation'},
                    square=True, linewidths=0.5)
        axes[idx + 1].set_title(f'{method_name}', fontsize=12, fontweight='bold')
        axes[idx + 1].set_xlabel('')
        axes[idx + 1].set_ylabel('')
    
    plt.tight_layout()
    
    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {savepath}")
    
    plt.show()


def plot_correlation_difference_heatmap(
    real_data_path: str,
    syn_data_paths: List[str],
    method_names: List[str],
    seeds: List[int],
    features: Optional[List[str]] = None,
    target_column: str = "event",
    tte_column: str = "duration",
    correlation_method: str = "pearson",
    savepath: Optional[str] = None,
    figsize: tuple = (18, 5),
    cmap: str = "RdBu_r",
    vmin: float = -0.5,
    vmax: float = 0.5
):
    warnings.filterwarnings("ignore")
    
    real_df = pd.read_csv(real_data_path)
    
    if features is None:
        features = [col for col in real_df.columns if col not in [target_column, tte_column]]
    
    real_data = real_df[features]
    
    if correlation_method == "pearson":
        real_corr = real_data.corr(method='pearson')
    elif correlation_method == "spearman":
        real_corr = real_data.corr(method='spearman')
    else:
        raise ValueError("correlation_method must be 'pearson' or 'spearman'")
    
    n_plots = len(syn_data_paths)
    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    
    if n_plots == 1:
        axes = [axes]
    
    for idx, (syn_path, method_name, seed) in enumerate(zip(syn_data_paths, method_names, seeds)):
        syn_df = pd.read_csv(syn_path)
        syn_data = syn_df[features]
        
        if correlation_method == "pearson":
            syn_corr = syn_data.corr(method='pearson')
        else:
            syn_corr = syn_data.corr(method='spearman')
        
        corr_diff = syn_corr - real_corr
        
        rmse = np.sqrt(np.mean(corr_diff.values ** 2))
        
        sns.heatmap(corr_diff, annot=True, fmt='.2f', cmap=cmap, vmin=vmin, vmax=vmax,
                    ax=axes[idx], center=0, annot_kws={'fontsize': 6},
                    cbar_kws={'label': 'Correlation Difference (Synthetic - Real)'},
                    square=True, linewidths=0.5)
        axes[idx].set_title(f'{method_name}\nRMSE = {rmse:.3f}', 
                           fontsize=8, fontweight='bold')
        axes[idx].set_xlabel('')
        axes[idx].set_ylabel('')
        axes[idx].tick_params(labelsize=6)
    
    plt.tight_layout()
    
    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {savepath}")
    
    plt.show()


def plot_combined_feature_analysis(
    real_data_path: str,
    syn_data_paths: List[str],
    method_names: List[str],
    seeds: List[int],
    continuous_features: List[str],
    discrete_features: List[str],
    target_column: str = "event",
    tte_column: str = "duration",
    save_prefix: Optional[str] = None
):
    plot_continuous_features_comparison(
        real_data_path, syn_data_paths, method_names, continuous_features, seeds,
        target_column, tte_column,
        savepath=f"{save_prefix}_continuous.pdf" if save_prefix else None
    )
    
    plot_discrete_features_comparison(
        real_data_path, syn_data_paths, method_names, discrete_features, seeds,
        target_column, tte_column,
        savepath=f"{save_prefix}_discrete.pdf" if save_prefix else None
    )
    
    plot_correlation_difference_heatmap(
        real_data_path, syn_data_paths, method_names, seeds,
        features=None,
        target_column=target_column, tte_column=tte_column,
        correlation_method="pearson",
        savepath=f"{save_prefix}_correlation_diff.pdf" if save_prefix else None
    )


def plot_censored_uncensored_event_times(
    real_data_path: str,
    syn_data_paths: List[str],
    method_names: List[str],
    target_column: str = "event",
    tte_column: str = "duration",
    savepath: Optional[str] = None,
    figsize: tuple = (10, 12),
    bins: int = 30,
    alpha: float = 0.6,
    smoothing: bool = True,
    kde_bandwidth: float = 0.1
):
    warnings.filterwarnings("ignore")
    
    n_methods = len(syn_data_paths)
    if n_methods < 1 or n_methods > 4:
        raise ValueError("This function requires between 1 and 4 synthetic datasets")
    
    if len(method_names) != n_methods:
        raise ValueError(f"Number of method names ({len(method_names)}) must match number of synthetic datasets ({n_methods})")
    
    real_df = pd.read_csv(real_data_path)
    
    adjusted_figsize = (figsize[0], figsize[1] * n_methods / 4)
    fig, axes = plt.subplots(n_methods, 2, figsize=adjusted_figsize)
    
    if n_methods == 1:
        axes = axes.reshape(1, -1)
    
    for method_idx, (syn_path, method_name) in enumerate(zip(syn_data_paths, method_names)):
        syn_df = pd.read_csv(syn_path)
        
        real_censored = real_df[real_df[target_column] == 0][tte_column].dropna()
        real_uncensored = real_df[real_df[target_column] == 1][tte_column].dropna()
        syn_censored = syn_df[syn_df[target_column] == 0][tte_column].dropna()
        syn_uncensored = syn_df[syn_df[target_column] == 1][tte_column].dropna()
        
        ax_censored = axes[method_idx, 0]
        
        if smoothing and len(real_censored) > 1 and len(syn_censored) > 1:
            x_range = np.linspace(
                min(real_censored.min(), syn_censored.min()),
                max(real_censored.max(), syn_censored.max()),
                200
            )
            
            if len(real_censored) > 1:
                kde_real = gaussian_kde(real_censored, bw_method=kde_bandwidth)
                ax_censored.fill_between(x_range, kde_real(x_range), alpha=alpha, 
                                        color='#882E72', label='Real Data')
            
            if len(syn_censored) > 1:
                kde_syn = gaussian_kde(syn_censored, bw_method=kde_bandwidth)
                ax_censored.fill_between(x_range, kde_syn(x_range), alpha=alpha, 
                                        color='#44aa99', label=method_name)
        else:
            bin_range = (
                min(real_censored.min(), syn_censored.min()),
                max(real_censored.max(), syn_censored.max())
            )
            ax_censored.hist(real_censored, bins=bins, range=bin_range, alpha=alpha, 
                           color='#882E72', label='Real Data', density=True, 
                           edgecolor='black', linewidth=0.5)
            ax_censored.hist(syn_censored, bins=bins, range=bin_range, alpha=alpha, 
                           color='#44aa99', label=method_name, density=True, 
                           edgecolor='black', linewidth=0.5)
        
        ax_censored.set_ylabel('Density', fontsize=10)
        if method_idx == 0:
            ax_censored.set_title('Censored (E=0)', fontsize=12, fontweight='bold')
            ax_censored.legend(loc='upper right', fontsize=8)
        if method_idx == n_methods - 1:
            ax_censored.set_xlabel('Time to Censoring', fontsize=10)
        ax_censored.grid(True, alpha=0.3, linestyle='--')
        
        ax_censored.text(-0.35, 0.5, method_name, transform=ax_censored.transAxes,
                       fontsize=11, fontweight='bold', va='center', ha='center',
                       rotation=90)
        
        ax_uncensored = axes[method_idx, 1]
        
        if smoothing and len(real_uncensored) > 1 and len(syn_uncensored) > 1:
            x_range = np.linspace(
                min(real_uncensored.min(), syn_uncensored.min()),
                max(real_uncensored.max(), syn_uncensored.max()),
                200
            )
            
            if len(real_uncensored) > 1:
                kde_real = gaussian_kde(real_uncensored, bw_method=kde_bandwidth)
                ax_uncensored.fill_between(x_range, kde_real(x_range), alpha=alpha, 
                                          color='#882E72', label='Real Data')
            
            if len(syn_uncensored) > 1:
                kde_syn = gaussian_kde(syn_uncensored, bw_method=kde_bandwidth)
                ax_uncensored.fill_between(x_range, kde_syn(x_range), alpha=alpha, 
                                          color='#44aa99', label=method_name)
        else:
            bin_range = (
                min(real_uncensored.min(), syn_uncensored.min()),
                max(real_uncensored.max(), syn_uncensored.max())
            )
            ax_uncensored.hist(real_uncensored, bins=bins, range=bin_range, alpha=alpha, 
                             color='#882E72', label='Real Data', density=True, 
                             edgecolor='black', linewidth=0.5)
            ax_uncensored.hist(syn_uncensored, bins=bins, range=bin_range, alpha=alpha, 
                             color='#44aa99', label=method_name, density=True, 
                             edgecolor='black', linewidth=0.5)
        
        ax_uncensored.set_ylabel('Density', fontsize=10)
        if method_idx == 0:
            ax_uncensored.set_title('Uncensored (E=1)', fontsize=12, fontweight='bold')
        if method_idx == n_methods - 1:
            ax_uncensored.set_xlabel('Time to Event', fontsize=10)
        ax_uncensored.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout(rect=[0.05, 0, 1, 1])
    
    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {savepath}")
    
    plt.show()
