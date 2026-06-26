📈 LQ45 Portfolio Optimizer — Markowitz Mean-Variance
> **Python-based portfolio optimization using Modern Portfolio Theory to construct the optimal equity portfolio from the LQ45 universe (2022–2024).**
🎯 Objective
Apply Markowitz mean-variance optimization to identify the Maximum Sharpe Ratio and Minimum Variance portfolios from 20 LQ45 stocks, visualizing the efficient frontier via Monte Carlo simulation (5,000 portfolios).
🛠️ Tools
`Python` · `Pandas` · `NumPy` · `SciPy` · `yfinance` · `Matplotlib` · `Seaborn`
🔍 Methodology
Step	Detail
Data	20 LQ45 stocks via yfinance (2022–2024)
Returns	Daily → Annualized expected return
Risk	Annualized covariance matrix
Optimization	SciPy SLSQP — maximize Sharpe, minimize variance
Simulation	5,000 Monte Carlo random portfolios
Risk-Free Rate	6.5% (BI Rate average 2022–2024)
📊 Visualizations
Efficient Frontier — 5,000 simulated portfolios, color-coded by Sharpe ratio, with Max Sharpe ★ and Min Variance ◆ highlighted
Portfolio Weights — horizontal bar chart for both optimal portfolios
Correlation Heatmap — pairwise correlation of all 20 LQ45 stocks
📁 Structure
```
lq45-portfolio-optimizer/
├── lq45_portfolio_optimizer.py
├── README.md
└── outputs/
    ├── plot_efficient_frontier.png
    ├── plot_portfolio_weights.png
    └── plot_correlation_heatmap.png
```
🚀 How to Run
```bash
# Google Colab:
!pip install yfinance pandas numpy scipy matplotlib seaborn
# Paste cell by cell and run

# Local:
pip install yfinance pandas numpy scipy matplotlib seaborn
python lq45_portfolio_optimizer.py
```
📌 CV Bullet (Finance/IR/Analytics CV — Analytical Projects)
> **LQ45 Portfolio Optimizer** | Python, SciPy, yfinance | 2024
> Applied Markowitz mean-variance optimization on 20 LQ45 stocks (2022–2024); constructed Maximum Sharpe Ratio and Minimum Variance portfolios via SciPy SLSQP; visualized efficient frontier from 5,000 Monte Carlo simulations and generated stock correlation heatmap to support portfolio construction decisions.
👤 Author
Ferdy Febrian Iskandar · iskandarferdy559@gmail.com · Medium
Data sourced from Yahoo Finance. For educational and portfolio purposes only. Not financial advice.
