# ============================================================
# LQ45 Portfolio Optimizer — Markowitz Mean-Variance
# Author: Ferdy Febrian Iskandar
# Tools: Python, Pandas, NumPy, SciPy, Matplotlib, yfinance
# ============================================================

# CELL 1: Install & Import
# !pip install yfinance pandas numpy scipy matplotlib seaborn  # uncomment if needed

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

print("✅ Libraries loaded.")

# CELL 2: LQ45 Constituent Tickers (representative sample — 20 stocks)
# ----------------------------------------------------------------------
# Full LQ45 has 45 stocks; we use 20 most liquid for optimization stability
TICKERS = {
    'BBCA': 'BCA',        'BBRI': 'BRI',        'BMRI': 'Mandiri',
    'TLKM': 'Telkom',     'ASII': 'Astra',       'UNVR': 'Unilever',
    'ICBP': 'Indofood CB','KLBF': 'Kalbe',       'EXCL': 'XL Axiata',
    'INDF': 'Indofood',   'HMSP': 'HM Sampoerna','GGRM': 'Gudang Garam',
    'ANTM': 'Aneka Tambang','PTBA': 'Bukit Asam', 'ADRO': 'Adaro',
    'BBNI': 'BNI',        'SMGR': 'Semen Indonesia','INCO': 'Vale Indonesia',
    'ITMG': 'Indo Tambangraya','PGAS': 'PGN'
}

TICKERS_JK = [f'{t}.JK' for t in TICKERS.keys()]
RISK_FREE   = 0.065   # BI Rate average 2022–2024 (6.5% annualized)
START, END  = '2022-01-01', '2024-12-31'
N_SIM       = 5000    # Monte Carlo simulations

print(f"📥 Downloading {len(TICKERS_JK)} LQ45 stocks ({START} to {END})...")
raw = yf.download(TICKERS_JK, start=START, end=END, auto_adjust=True, progress=True)
prices = raw['Close'].dropna(how='all', axis=1)

# Rename columns: remove .JK suffix
prices.columns = [c.replace('.JK','') for c in prices.columns]
prices.dropna(thresh=int(len(prices)*0.8), axis=1, inplace=True)
prices.fillna(method='ffill', inplace=True)
prices.dropna(inplace=True)

available = list(prices.columns)
print(f"✅ {len(available)} stocks loaded: {available}")

# CELL 3: Calculate Returns & Statistics
# ----------------------------------------
daily_ret   = prices.pct_change().dropna()
annual_ret  = daily_ret.mean() * 252
cov_matrix  = daily_ret.cov() * 252
corr_matrix = daily_ret.corr()

print("\n📊 Expected Annual Returns (top 5):")
print(annual_ret.sort_values(ascending=False).head(5).apply(lambda x: f"{x*100:.1f}%"))

# CELL 4: Portfolio Functions
# ----------------------------
def portfolio_performance(weights, returns, cov):
    ret = np.dot(weights, returns)
    vol = np.sqrt(weights @ cov @ weights)
    sharpe = (ret - RISK_FREE) / vol
    return ret, vol, sharpe

def neg_sharpe(weights, returns, cov):
    return -portfolio_performance(weights, returns, cov)[2]

def min_variance_obj(weights, cov):
    return portfolio_performance(weights, np.zeros(len(weights)), cov)[1]

n = len(available)
bounds      = tuple((0, 1) for _ in range(n))
constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
w0          = np.array([1/n] * n)

# CELL 5: Optimize — Max Sharpe & Min Variance
# -----------------------------------------------
res_sharpe = minimize(neg_sharpe, w0,
                      args=(annual_ret.values, cov_matrix.values),
                      method='SLSQP', bounds=bounds, constraints=constraints)

res_minvar = minimize(min_variance_obj, w0,
                      args=(cov_matrix.values,),
                      method='SLSQP', bounds=bounds, constraints=constraints)

w_sharpe = res_sharpe.x
w_minvar = res_minvar.x

ret_s, vol_s, sh_s = portfolio_performance(w_sharpe, annual_ret.values, cov_matrix.values)
ret_v, vol_v, sh_v = portfolio_performance(w_minvar, annual_ret.values, cov_matrix.values)

print(f"\n🏆 Max Sharpe Portfolio:   Return={ret_s*100:.1f}% | Vol={vol_s*100:.1f}% | Sharpe={sh_s:.2f}")
print(f"🛡️  Min Variance Portfolio: Return={ret_v*100:.1f}% | Vol={vol_v*100:.1f}% | Sharpe={sh_v:.2f}")

# CELL 6: Monte Carlo Simulation — Efficient Frontier
# -----------------------------------------------------
sim_returns, sim_vols, sim_sharpes, sim_weights = [], [], [], []

for _ in range(N_SIM):
    w = np.random.dirichlet(np.ones(n))
    r, v, s = portfolio_performance(w, annual_ret.values, cov_matrix.values)
    sim_returns.append(r)
    sim_vols.append(v)
    sim_sharpes.append(s)
    sim_weights.append(w)

sim_returns  = np.array(sim_returns)
sim_vols     = np.array(sim_vols)
sim_sharpes  = np.array(sim_sharpes)

print(f"\n✅ {N_SIM:,} portfolio simulations complete.")

# CELL 7: Plot 1 — Efficient Frontier
# -------------------------------------
fig, ax = plt.subplots(figsize=(12, 7))
sc = ax.scatter(sim_vols*100, sim_returns*100, c=sim_sharpes,
                cmap='viridis', alpha=0.4, s=8)
plt.colorbar(sc, ax=ax, label='Sharpe Ratio')

ax.scatter(vol_s*100, ret_s*100, marker='*', color='#E53935', s=400,
           zorder=5, label=f'Max Sharpe (SR={sh_s:.2f})')
ax.scatter(vol_v*100, ret_v*100, marker='D', color='#1565C0', s=150,
           zorder=5, label=f'Min Variance (SR={sh_v:.2f})')

# Individual stocks
for i, stock in enumerate(available):
    ax.scatter(np.sqrt(cov_matrix.iloc[i,i])*100, annual_ret.iloc[i]*100,
               marker='x', color='gray', s=40, zorder=3)
    ax.annotate(stock, (np.sqrt(cov_matrix.iloc[i,i])*100, annual_ret.iloc[i]*100),
                fontsize=7, color='gray', xytext=(4,2), textcoords='offset points')

ax.set_title('LQ45 Efficient Frontier — Markowitz Mean-Variance Optimization (2022–2024)',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Annualized Volatility (%)', fontsize=11)
ax.set_ylabel('Annualized Expected Return (%)', fontsize=11)
ax.legend(fontsize=10)
ax.grid(alpha=0.25)
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig('plot_efficient_frontier.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: plot_efficient_frontier.png")

# CELL 8: Plot 2 — Optimal Portfolio Weights
# --------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

def plot_weights(ax, weights, stocks, title, color):
    df_w = pd.DataFrame({'Stock': stocks, 'Weight': weights*100})
    df_w = df_w[df_w['Weight'] > 0.5].sort_values('Weight', ascending=True)
    bars = ax.barh(df_w['Stock'], df_w['Weight'], color=color, edgecolor='white')
    for bar, val in zip(bars, df_w['Weight']):
        ax.text(val+0.2, bar.get_y()+bar.get_height()/2, f'{val:.1f}%', va='center', fontsize=9)
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel('Portfolio Weight (%)')
    ax.grid(axis='x', alpha=0.3)
    ax.spines[['top','right']].set_visible(False)

plot_weights(axes[0], w_sharpe, available,
             f'Max Sharpe Portfolio\nReturn={ret_s*100:.1f}% | Vol={vol_s*100:.1f}% | SR={sh_s:.2f}',
             '#E53935')
plot_weights(axes[1], w_minvar, available,
             f'Min Variance Portfolio\nReturn={ret_v*100:.1f}% | Vol={vol_v*100:.1f}% | SR={sh_v:.2f}',
             '#1565C0')

plt.suptitle('Optimal Portfolio Composition — LQ45 Universe', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plot_portfolio_weights.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: plot_portfolio_weights.png")

# CELL 9: Plot 3 — Correlation Heatmap
# ---------------------------------------
fig, ax = plt.subplots(figsize=(12, 9))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',
            cmap='RdYlGn', center=0, linewidths=0.4,
            annot_kws={'size': 7}, ax=ax,
            cbar_kws={'label': 'Correlation'})
ax.set_title('LQ45 Stock Correlation Matrix (2022–2024)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plot_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: plot_correlation_heatmap.png")

# CELL 10: Summary Table
# -----------------------
print("\n" + "="*65)
print("📋 PORTFOLIO SUMMARY")
print("="*65)

summary = pd.DataFrame({
    'Stock': available,
    'Exp. Return (%)': (annual_ret.values * 100).round(1),
    'Volatility (%)': (np.sqrt(np.diag(cov_matrix.values)) * 100).round(1),
    'Max Sharpe Weight (%)': (w_sharpe * 100).round(1),
    'Min Var Weight (%)': (w_minvar * 100).round(1),
})
summary = summary.sort_values('Max Sharpe Weight (%)', ascending=False)
print(summary.to_string(index=False))

print(f"\n✅ LQ45 Portfolio Optimizer complete.")
print(f"   Risk-Free Rate assumed: {RISK_FREE*100}% (BI Rate avg 2022–2024)")
