import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import fcluster
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import pdist
from tslearn.metrics import dtw
import pickle
import os

print('Here 1', flush=True) 

def dtw_wrapper(u, v):
    # Check for NaN or empty arrays
    if len(u) == 0 or len(v) == 0:
        return np.inf
    if np.isnan(u).all() or np.isnan(v).all():
        return np.inf
    # Handle NaN values by filling with 0 or forward fill
    u_clean = np.nan_to_num(u, nan=0.0)
    v_clean = np.nan_to_num(v, nan=0.0)
    return dtw(u_clean, v_clean, global_constraint="sakoe_chiba", sakoe_chiba_radius=5)


with open("dictTickerDailyReturnsPercentAdjusted.pkl", "rb") as f:
    dictTickerDailyReturnsPercentAdjusted = pickle.load(f)

# Prepare data for clustering
tickers = list(dictTickerDailyReturnsPercentAdjusted.keys())
time_series_data = []

cluster_tables = {}
dendrograms = {}

# Make Dictionary into DF with columns as tickers, rows as dates, and values as returns
all_dates = sorted(set(date for returns in dictTickerDailyReturnsPercentAdjusted.values() for date in returns), key=lambda x: x)

returns_df = (
    pd.DataFrame({
        ticker: dict(dictTickerDailyReturnsPercentAdjusted[ticker])
        for ticker in tickers
    })
    .sort_index()
)

print('Here 2', flush=True) 

# Write main function to generate hierarchical clusters using DTW
def generate_hierarchical_clusters(returns_df, window_size=30, start_date=None, end_date=None, slide_step=1):
    for t0 in pd.date_range(start=start_date, end=end_date):
        window_returns = returns_df.loc[:t0].tail(window_size)
        
        # If any ticker has NaN in this window, drop it
        window_returns = window_returns.dropna(axis=1)

        if window_returns.shape[1] < 2:
            continue  # Need at least two tickers to cluster

        window_returns = window_returns.T
        
        # Filter out rows (tickers) that have all NaN or are empty
        valid_mask = ~window_returns.isna().all(axis=1)
        window_returns = window_returns[valid_mask]
        
        if window_returns.shape[0] < 2:
            continue  # Need at least two valid tickers to cluster
        
        returns_array = window_returns.values.astype(float)
        
        # Additional check: filter out any rows that are all NaN or have zero length
        valid_rows = []
        valid_indices = []
        for idx, row in enumerate(returns_array):
            if len(row) > 0 and not np.isnan(row).all():
                valid_rows.append(row)
                valid_indices.append(idx)
        
        if len(valid_rows) < 2:
            continue
        
        returns_array_clean = np.array(valid_rows)
        valid_tickers = window_returns.index[valid_indices]

        try:
            distance_matrix = pdist(returns_array_clean, metric=dtw_wrapper)
        except Exception as e:
            print(f"Error computing distance matrix for {t0.date()}: {e}", flush=True)
            continue

        # Complete is b/w furthest points
        similarities_df = linkage(distance_matrix, method="complete")

        max_dist = np.max(similarities_df[:, 2])
        t = 0.5 * max_dist

        clusters = fcluster(similarities_df, t=t, criterion='distance')

        cluster_labels = pd.Series(
            clusters,
            index=valid_tickers,
            name="cluster"
        )

        # Cache this graph in a dict w/ keys corresponding to timestep
        cluster_tables[t0] = cluster_labels
        dendrograms[t0] = similarities_df

        print(f"Generated clusters for window ending on {t0.date()} with {len(set(clusters))} clusters.",flush=True)



    return cluster_tables, dendrograms

cluster_tables, dendrograms = generate_hierarchical_clusters(
    returns_df,
    window_size=30,
    start_date="2005-01-31",
    end_date="2023-12-31",
    slide_step=1
)   

# Save cluster_tables and dendrograms using pickle
output_dir = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(output_dir, "cluster_tables.pkl"), "wb") as f:
    pickle.dump(cluster_tables, f)
with open(os.path.join(output_dir, "dendrograms.pkl"), "wb") as f:
    pickle.dump(dendrograms, f)
print(f"Saved cluster_tables and dendrograms to {output_dir}", flush=True)

# Plot Dendrograms with horizontal slider below it so we can see how they evolve over time
if len(dendrograms) > 0:
    # Sort timestamps for slider
    sorted_timestamps = sorted(dendrograms.keys())
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(12, 8))
    plt.subplots_adjust(bottom=0.25)
    
    # Initial plot
    current_idx = 0
    t0 = sorted_timestamps[current_idx]
    similarities_df = dendrograms[t0]
    cluster_labels = cluster_tables[t0]
    
    # Create initial dendrogram
    dn = dendrogram(similarities_df, labels=list(cluster_labels.index), ax=ax)
    max_dist = np.max(similarities_df[:, 2])
    ax.axhline(y=0.5 * max_dist, color='r', linestyle='--', label='Cut threshold')
    ax.set_title(f"Dendrogram for window ending on {t0.date()}")
    ax.set_xlabel("Tickers")
    ax.set_ylabel("Distance")
    ax.legend()
    
    # Create slider
    ax_slider = plt.axes([0.2, 0.1, 0.6, 0.03])
    slider = Slider(
        ax_slider,
        'Timeframe',
        0,
        len(sorted_timestamps) - 1,
        valinit=current_idx,
        valstep=1,
        valfmt='%d'
    )
    
    def update(val):
        idx = int(slider.val)
        t0 = sorted_timestamps[idx]
        similarities_df = dendrograms[t0]
        cluster_labels = cluster_tables[t0]
        
        # Clear axis and redraw
        ax.clear()
        dn = dendrogram(similarities_df, labels=list(cluster_labels.index), ax=ax)
        max_dist = np.max(similarities_df[:, 2])
        ax.axhline(y=0.5 * max_dist, color='r', linestyle='--', label='Cut threshold')
        ax.set_title(f"Dendrogram for window ending on {t0.date()}")
        ax.set_xlabel("Tickers")
        ax.set_ylabel("Distance")
        ax.legend()
        fig.canvas.draw_idle()
    
    slider.on_changed(update)
    
    plt.show()
    
    # Save the figure with slider (this saves the initial state)
    fig.savefig(os.path.join(output_dir, "dendrogram_with_slider.png"), dpi=150, bbox_inches='tight')
    print(f"Saved dendrogram plot to {os.path.join(output_dir, 'dendrogram_with_slider.png')}", flush=True)
else:
    print("No dendrograms to plot.", flush=True)


