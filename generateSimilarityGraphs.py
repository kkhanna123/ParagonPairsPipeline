import pickle
import pandas as pd
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity




# Load dictTickerDailyReturnsPercentAdjusted from a file using pickle
with open("dictTickerDailyReturnsPercentAdjusted.pkl", "rb") as f:
    dictTickerDailyReturnsPercentAdjusted = pickle.load(f)

# Make every ticker a node in the graph and make the similarity between every pair of tickers the value of the edge between the corresponding nodes (Generate a new graph for every 30 day roding window slide window 1 day at a time, for every graph only consider tickers with existing values for every datetime in the list of included datetimes)

window_size = 30
all_dates = sorted(set(date for returns in dictTickerDailyReturnsPercentAdjusted.values() for date in returns), key=lambda x: x)    

graphs = []

for start_idx in range(len(all_dates) - window_size + 1):
    end_idx = start_idx + window_size
    window_dates = all_dates[start_idx:end_idx]
    
    # Filter tickers that have data for all dates in the window
    filtered_tickers = {
        ticker: [ret for date, ret in returns if date in window_dates]
        for ticker, returns in dictTickerDailyReturnsPercentAdjusted.items()
        if all(date in dictTickerDailyReturnsPercentAdjusted[ticker] for date in window_dates)
    }
    
    if len(filtered_tickers) < 2:
        continue  # Need at least two tickers to compute similarity
    
    # Create a DataFrame for the returns in the current window
    returns_matrix = pd.DataFrame.from_dict(filtered_tickers, orient='index', columns=window_dates)
    
    # Compute cosine similarity
    similarity_matrix = cosine_similarity(returns_matrix)

    # Create a graph from the similarity matrix
    G = nx.Graph()
    
    tickers = list(returns_matrix.index)
    for i in range(len(tickers)):
        for j in range(i + 1, len(tickers)):
            G.add_edge(tickers[i], tickers[j], weight=similarity_matrix[i][j])
    
    graphs.append((window_dates, G))

# Save the list of graphs to a file using pickle

with open("similarity_graphs.pkl", "wb") as f:
    pickle.dump(graphs, f)