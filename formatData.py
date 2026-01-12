import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import seaborn as sns

def load_data(file_path):
    """Load data from a CSV file."""
    return pd.read_csv(file_path)


data_df = load_data("./daily_returns.csv")
# print(data_df.head())
# print(data_df.columns)

dictTickerDailyReturnsPercentAdjusted = {}

for ticker in data_df['Ticker'].unique():
    #print(f"Processing ticker: {ticker}")

    ticker_data = data_df[data_df['Ticker'] == ticker]

    dictTickerDailyReturnsPercentAdjusted[ticker] = list(
        zip(
            pd.to_datetime(ticker_data['DlyCalDt']),
            ticker_data['DlyRet'].astype(float) * 100
        )
    )

# Save dictTickerDailyReturnsPercentAdjusted to a file using pickle
import pickle       
with open("dictTickerDailyReturnsPercentAdjusted.pkl", "wb") as f:
    pickle.dump(dictTickerDailyReturnsPercentAdjusted, f)


