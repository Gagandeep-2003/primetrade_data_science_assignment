# Trader Performance vs. Bitcoin Market Sentiment

## Executive summary

The analysis covers **800 trades**, **30 accounts**, and **3 coins** from **2024-01-01 02:09** through **2024-02-09 23:44**. Total Closed PnL was **190.13**, average Closed PnL was **0.24** per trade, and the overall win rate was **48.9%**. Sentiment was matched to **800** trades.

## Key findings

1. **PnL varies across sentiment classes:** Fear had the highest average trade PnL (5.76), while Extreme Greed had the lowest (-5.50).
2. **Hit rate changes with sentiment:** win rate ranged from 40.6% in Greed to 55.1% in Fear.
3. **Fear vs. Greed:** average PnL was 4.69 in Fear and -4.80 in Greed. The difference favored Fear by 9.49 per trade and was statistically significant (Welch p=3.392e-05, Cohen's d=0.32).
4. **Continuous sentiment relationship:** Fear & Greed value had a daily Pearson correlation of -0.530 with daily total PnL; this is negative and moderate in magnitude.
5. **Direction matters by regime:** the strongest observed combination was SELL during Fear (average PnL 6.92, win rate 59.9%); the weakest was BUY during Greed (average PnL -8.43).
6. **Position-size proxy:** Fear showed the highest mean notional-to-start-position multiple (1.11). This is a sizing proxy, not true leverage, because account equity/margin is unavailable.
7. **Trader heterogeneity is material:** the dataset contains 30 accounts and 3 coins; 3 accounts met the strict consistency rule of adequate activity and positive total PnL in both Fear and Greed.

## Actionable recommendations

1. Use sentiment-specific risk limits: consider allowing more risk only in Fear after validating the effect out of sample, and tighten sizing or entry criteria in Extreme Greed.
2. Calibrate entry thresholds by regime rather than using one universal signal; require stronger confirmation where historical win rate is lower.
3. Treat the Fear regime as a potentially meaningful strategy feature, but confirm stability with rolling or walk-forward validation before deployment.
4. Evaluate a regime-direction filter that prioritizes SELL setups in Fear and reduces exposure to BUY setups in Greed.
5. Add account equity, margin used, and liquidation-distance fields to calculate true leverage and test whether excessive leverage drives regime-specific drawdowns.
6. Use account-level fixed effects or hierarchical models so aggregate results are not dominated by a few high-volume traders. Consider mirroring only traders whose edge persists across regimes and after fees.

## Statistical interpretation

The analysis reports Welch's t-test for broad Fear versus Greed, one-way ANOVA across detailed sentiment classes, a non-parametric Kruskal-Wallis robustness check, and Pearson/Spearman correlations. A p-value below 0.05 is treated as statistically significant, but economic magnitude, distribution skew, repeated trades from the same accounts, and multiple testing must also be considered.

| test                                                            |   statistic |   p_value |   effect_size |   n |
|:----------------------------------------------------------------|------------:|----------:|--------------:|----:|
| Welch t-test: Fear vs Greed Closed PnL                          |     4.175   | 3.392e-05 |       0.3223  | 678 |
| One-way ANOVA: Closed PnL across sentiment classes              |     4.597   | 0.001127  |       0.02261 | 800 |
| Kruskal-Wallis: Closed PnL across sentiment classes             |    18.27    | 0.001093  |     nan       | 800 |
| Pearson correlation: sentiment value vs Closed PnL              |    -0.1319  | 0.0001821 |      -0.1319  | 800 |
| Spearman correlation: sentiment value vs Closed PnL             |    -0.1311  | 0.0001996 |      -0.1311  | 800 |
| Pearson correlation: sentiment value vs Absolute Size USD       |    -0.05011 | 0.1568    |      -0.05011 | 800 |
| Spearman correlation: sentiment value vs Absolute Size USD      |    -0.0248  | 0.4836    |      -0.0248  | 800 |
| Pearson correlation: sentiment value vs Win indicator           |    -0.1071  | 0.002428  |      -0.1071  | 800 |
| Spearman correlation: sentiment value vs Win indicator          |    -0.1077  | 0.002275  |      -0.1077  | 800 |
| Pearson correlation: sentiment value vs Position-size multiple  |    -0.04015 | 0.4169    |      -0.04015 | 411 |
| Spearman correlation: sentiment value vs Position-size multiple |     0.02524 | 0.61      |       0.02524 | 411 |

## Consistently profitable traders

A trader qualifies only if they have at least 10 trades in both broad Fear and Greed regimes and positive total PnL in each. This rule reduces rankings driven by very small samples.

| Account   |   fear_trades |   greed_trades |   fear_total_pnl |   greed_total_pnl |   combined_total_pnl |   fear_win_rate |   greed_win_rate |
|:----------|--------------:|---------------:|-----------------:|------------------:|---------------------:|----------------:|-----------------:|
| A011      |            14 |             15 |          128.682 |           238.503 |              367.185 |           0.643 |            0.800 |
| A004      |            21 |             14 |          307.540 |            58.714 |              366.254 |           0.667 |            0.500 |
| A030      |            12 |             12 |           67.526 |            65.870 |              133.396 |           0.667 |            0.667 |

## Limitations

- The Fear & Greed score is daily, while trades are intraday; every trade on a given date receives the same sentiment value.
- Closed PnL may be recorded only on closing or reducing transactions, so treating every row as an independent realized trade can overstate the effective sample size.
- Trades from the same account are not independent. A panel model or clustered standard errors would be more rigorous than simple row-level tests.
- True leverage cannot be calculated from the supplied schema because account equity and margin used are absent. The reported position-size multiple is only a proxy.
- Results are observational and do not establish that sentiment causes performance.
- Multiple comparisons, coin mix, market volatility, and trader selection may confound the observed relationships.

## Recommended next steps

1. Add BTC returns, realized volatility, funding rates, open interest, account equity, and true leverage/margin data.
2. Reconstruct complete positions or round trips so entry and exit behavior is measured consistently.
3. Use account- and coin-level fixed effects, clustered standard errors, and walk-forward validation.
4. Test non-linear sentiment effects, lags, interactions with BUY/SELL direction, and regime transitions rather than only same-day levels.
5. Validate any strategy rule on a holdout period including fees, slippage, and capacity constraints.