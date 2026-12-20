# Pairs-Trading-Implementation
Tried implementing the Long-short pairs trading strategy across Equities on SP500.

We tested seven economically linked pairs (KO/PEP, XOM/CVX, HD/LOW, V/MA, UPS/FDX, GLD/SLV, INTC/AMD) on daily data from 2006 to 2026. The goal was to see whether the cointegrated pairs follow the mean-reverting principle and generate a profitable trading strategy.
We compared rolling OLS against a Kalman filter hedge, and daily rehedging against frozen hedges, across a grid of lookbacks and entry Z-score thresholds. Three key takeaways that I would like to highlight:

1. Lookback periods do not always follow a linear pattern
With a frozen hedge, the 252-day lookback was profitable at every entry threshold and peaked at 70.8 bps gross per trade at a z-score of 1.5. The 60-day window peaked at only 4.2 bps. The 120-day window lost 4.8 to 18.7 bps per trade at every threshold. Our reading is that 120 days is long enough to cross a regime change but too short to cover a full cycle. Its estimates blend two market environments and describe neither, which we called regime smearing. With a frozen hedge, that blurred estimate is locked in at entry and stays wrong for the whole trade. A 60-day window tracks the current regime, and a 252-day window covers a full annual cycle; this helps explain why the middle lookback underperforms.

2. A dynamic hedge ratio looks attractive, but it is expensive.
Recalculating the hedge daily means more trades, more transaction costs, and more computation. A rehedged OLS strategy made 1,253 trades and earned +7,725 bps gross, but it lost 6,444 bps once costs reached 5 bps per unit of turnover. A frozen hedge trades only at entry and exit. Across all 30 configurations we tested, every rehedged one was negative at 5 bps. The only three that stayed positive were frozen with a 252-day lookback, and the best of them returned about 23% cumulatively after costs.

3. A high win rate does not make a good strategy.
A walk-forward Kalman design won 62.9% of its trades and still lost about 4,000 bps in total before costs. Winning often matters less than how much each win and each loss is worth. Taking small profits and absorbing a few large losses can look good on a win-rate chart and still lose money.

These were all historical research estimates and not a live strategy. The next step is to test the frozen 252-day, 1.5 z-score rule on unseen data with borrow fees and slippage included.
