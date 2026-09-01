import yfinance as yf

ticker = "RELIANCE.NS"

df = yf.download(
    ticker,
    start="2015-01-01",
    end="2026-08-26",
    auto_adjust=False
)

print("First 5 rows:")
print(df.head())

print("\nLast 5 rows:")
print(df.tail())

print("\nDataset shape:")
print(df.shape)

print("\nDataset information:")
df.info()

df.to_csv("reliance_historical.csv")

print("\nHistorical data downloaded successfully!")
print("File: reliance_historical.csv")