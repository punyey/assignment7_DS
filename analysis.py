import pandas as pd
import numpy as np
from scipy.stats import norm

df = pd.read_csv('data.csv', encoding='latin1', low_memory=False)

x = df['no2'].dropna().values

# r = 102303567
a_r = 1.0
b_r = 0.9

z = x + a_r * np.sin(b_r * x)

mu, sigma = norm.fit(z)

lambda_val = 1 / (2 * sigma**2)
c_val = 1 / (sigma * np.sqrt(2 * np.pi))

print("Estimated Parameters:")
print(f"mu (mean): {mu}")
print(f"lambda: {lambda_val}")
print(f"c: {c_val}")
