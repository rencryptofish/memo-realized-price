# Project Learnings

## Bitcoin Realized Price Analysis

### Data Sources
- **CoinMetrics free data** (via GitHub) provides MVRV ratios which can be used to calculate realized price: `RealizedPrice = PriceUSD / CapMVRVCur`
- Coinglass API data is encrypted and not easily accessible without reverse engineering

### Key Findings

#### Crossover Statistics
- 27 bullish crossovers (price rises above realized) and 27 bearish crossovers (price drops below realized) identified since 2011
- Bitcoin spends approximately 15-20% of its history trading below realized price

#### Discount Period Characteristics
- Average duration below realized price: ~50 days
- Longest discount period: 190 days (Jan 2015 - Jul 2015)
- Deepest discount: -61% below realized (Oct 2011)
- More recent discounts tend to be shallower (-10% to -25%)

#### Forward Returns After Exiting Discount
| Holding Period | Mean Return | Median Return | Win Rate |
|----------------|-------------|---------------|----------|
| 30 Days        | +6.7%       | +4.2%         | 64%      |
| 90 Days        | +12.5%      | +2.2%         | 57%      |
| 180 Days       | +50.3%      | +54.6%        | 79%      |
| 365 Days       | +337%       | +128%         | 100%     |

#### Price - Realized Spread Behavior
- Bearish crossovers: Spread starts ~+20% premium, bottoms ~-20%, recovers to +100%+ by 1 year
- Bullish crossovers: Spread starts ~-15% discount, crosses zero, reaches +60-80% by 1 year
- Both crossover types lead to strong positive spreads by 365 days

### Trading Implications
1. **100% win rate at 365 days** after bullish crossover (price exits discount)
2. Buying at maximum discount yields best returns, but timing is difficult
3. Buying at discount exit (bullish crossover) still provides strong risk-adjusted returns
4. Deeper discounts historically correlate with better subsequent returns

### Technical Notes
- Use log scale for price path charts to better visualize drawdowns
- Event study methodology: Normalize prices to crossover point = 100
- Minimum 5-day duration filter helps identify significant discount periods vs noise
