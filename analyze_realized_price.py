#!/usr/bin/env python3
"""
Bitcoin Realized Price Analysis
Analyzes crossover and discount periods relative to realized price
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data(filepath='btc_coinmetrics.csv'):
    """Load CoinMetrics data and calculate realized price"""
    df = pd.read_csv(filepath)
    df['time'] = pd.to_datetime(df['time'])
    df = df.set_index('time')

    # Filter to rows with valid data
    df = df[df['PriceUSD'].notna() & df['CapMVRVCur'].notna()]
    df = df[df['CapMVRVCur'] > 0]  # Avoid division by zero

    # Calculate Realized Price
    # MVRV = Market Cap / Realized Cap
    # Realized Price = Price / MVRV
    df['RealizedPrice'] = df['PriceUSD'] / df['CapMVRVCur']

    # Calculate premium/discount percentage
    df['PremiumDiscount'] = ((df['PriceUSD'] - df['RealizedPrice']) / df['RealizedPrice']) * 100

    # Identify if price is above or below realized price
    df['AboveRealized'] = df['PriceUSD'] > df['RealizedPrice']

    return df

def identify_crossovers(df):
    """Identify crossover points where price crosses realized price"""
    crossovers = []

    for i in range(1, len(df)):
        prev_above = df['AboveRealized'].iloc[i-1]
        curr_above = df['AboveRealized'].iloc[i]

        if prev_above != curr_above:
            crossover_type = 'bullish' if curr_above else 'bearish'
            crossovers.append({
                'date': df.index[i],
                'type': crossover_type,
                'price': df['PriceUSD'].iloc[i],
                'realized_price': df['RealizedPrice'].iloc[i],
                'mvrv': df['CapMVRVCur'].iloc[i]
            })

    return pd.DataFrame(crossovers)

def identify_discount_periods(df):
    """Identify periods where price is below realized price (discount)"""
    discount_periods = []
    in_discount = False
    start_date = None
    start_price = None
    start_realized = None
    min_discount = 0
    max_discount_date = None

    for i in range(len(df)):
        is_discount = not df['AboveRealized'].iloc[i]
        discount_pct = df['PremiumDiscount'].iloc[i]

        if is_discount and not in_discount:
            # Start of discount period
            in_discount = True
            start_date = df.index[i]
            start_price = df['PriceUSD'].iloc[i]
            start_realized = df['RealizedPrice'].iloc[i]
            min_discount = discount_pct
            max_discount_date = df.index[i]
        elif is_discount and in_discount:
            # Continue discount period
            if discount_pct < min_discount:
                min_discount = discount_pct
                max_discount_date = df.index[i]
        elif not is_discount and in_discount:
            # End of discount period
            in_discount = False
            end_date = df.index[i-1] if i > 0 else df.index[i]
            duration = (end_date - start_date).days
            discount_periods.append({
                'start_date': start_date,
                'end_date': end_date,
                'duration_days': duration,
                'start_price': start_price,
                'end_price': df['PriceUSD'].iloc[i-1] if i > 0 else df['PriceUSD'].iloc[i],
                'start_realized': start_realized,
                'max_discount_pct': min_discount,
                'max_discount_date': max_discount_date
            })

    # Handle if still in discount at end of data
    if in_discount:
        end_date = df.index[-1]
        duration = (end_date - start_date).days
        discount_periods.append({
            'start_date': start_date,
            'end_date': end_date,
            'duration_days': duration,
            'start_price': start_price,
            'end_price': df['PriceUSD'].iloc[-1],
            'start_realized': start_realized,
            'max_discount_pct': min_discount,
            'max_discount_date': max_discount_date,
            'ongoing': True
        })

    return pd.DataFrame(discount_periods)

def calculate_forward_returns(df, crossovers, periods=[7, 30, 90, 180, 365]):
    """Calculate forward returns after crossover events"""
    results = []

    for _, cross in crossovers.iterrows():
        cross_date = cross['date']
        cross_price = cross['price']

        returns = {'date': cross_date, 'type': cross['type'], 'price': cross_price}

        for period in periods:
            future_date = cross_date + timedelta(days=period)
            if future_date in df.index:
                future_price = df.loc[future_date, 'PriceUSD']
            else:
                # Find closest date
                mask = df.index >= future_date
                if mask.any():
                    future_idx = df.index[mask][0]
                    future_price = df.loc[future_idx, 'PriceUSD']
                else:
                    future_price = np.nan

            if not np.isnan(future_price):
                returns[f'return_{period}d'] = ((future_price - cross_price) / cross_price) * 100
            else:
                returns[f'return_{period}d'] = np.nan

        results.append(returns)

    return pd.DataFrame(results)

def analyze_discount_subsequent_performance(df, discount_periods, periods=[30, 90, 180, 365]):
    """Analyze what happens after discount periods end"""
    results = []

    for _, period in discount_periods.iterrows():
        if period.get('ongoing', False):
            continue

        end_date = period['end_date']
        end_price = period['end_price']

        perf = {
            'discount_start': period['start_date'],
            'discount_end': end_date,
            'duration_days': period['duration_days'],
            'max_discount_pct': period['max_discount_pct'],
            'end_price': end_price
        }

        for p in periods:
            future_date = end_date + timedelta(days=p)
            if future_date in df.index:
                future_price = df.loc[future_date, 'PriceUSD']
            else:
                mask = df.index >= future_date
                if mask.any():
                    future_idx = df.index[mask][0]
                    future_price = df.loc[future_idx, 'PriceUSD']
                else:
                    future_price = np.nan

            if not np.isnan(future_price):
                perf[f'return_{p}d_after'] = ((future_price - end_price) / end_price) * 100
            else:
                perf[f'return_{p}d_after'] = np.nan

        results.append(perf)

    return pd.DataFrame(results)

def print_analysis_report(df, crossovers, discount_periods, crossover_returns, discount_performance):
    """Print comprehensive analysis report"""
    print("=" * 80)
    print("BITCOIN REALIZED PRICE ANALYSIS")
    print("=" * 80)

    # Data summary
    print(f"\n📊 DATA SUMMARY")
    print(f"   Date Range: {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}")
    print(f"   Total Days: {len(df)}")
    print(f"   Current Price: ${df['PriceUSD'].iloc[-1]:,.2f}")
    print(f"   Current Realized Price: ${df['RealizedPrice'].iloc[-1]:,.2f}")
    print(f"   Current MVRV: {df['CapMVRVCur'].iloc[-1]:.2f}")
    print(f"   Current Premium/Discount: {df['PremiumDiscount'].iloc[-1]:+.1f}%")

    # Crossover analysis
    print(f"\n📈 CROSSOVER ANALYSIS")
    print(f"   Total Crossovers: {len(crossovers)}")
    bullish = crossovers[crossovers['type'] == 'bullish']
    bearish = crossovers[crossovers['type'] == 'bearish']
    print(f"   Bullish Crossovers (price crosses above realized): {len(bullish)}")
    print(f"   Bearish Crossovers (price crosses below realized): {len(bearish)}")

    # Recent crossovers
    print(f"\n   Recent Crossovers (last 5):")
    for _, cross in crossovers.tail(5).iterrows():
        arrow = "↗️" if cross['type'] == 'bullish' else "↘️"
        print(f"   {arrow} {cross['date'].strftime('%Y-%m-%d')}: {cross['type'].upper()} at ${cross['price']:,.0f}")

    # Returns after bullish crossovers
    print(f"\n📊 RETURNS AFTER BULLISH CROSSOVERS (price crosses above realized)")
    if len(crossover_returns[crossover_returns['type'] == 'bullish']) > 0:
        bullish_returns = crossover_returns[crossover_returns['type'] == 'bullish']
        for col in ['return_7d', 'return_30d', 'return_90d', 'return_180d', 'return_365d']:
            if col in bullish_returns.columns:
                mean_ret = bullish_returns[col].mean()
                median_ret = bullish_returns[col].median()
                win_rate = (bullish_returns[col] > 0).mean() * 100
                print(f"   {col.replace('return_', '').replace('d', ' days')}: Mean={mean_ret:+.1f}%, Median={median_ret:+.1f}%, Win Rate={win_rate:.0f}%")

    # Returns after bearish crossovers
    print(f"\n📉 RETURNS AFTER BEARISH CROSSOVERS (price crosses below realized)")
    if len(crossover_returns[crossover_returns['type'] == 'bearish']) > 0:
        bearish_returns = crossover_returns[crossover_returns['type'] == 'bearish']
        for col in ['return_7d', 'return_30d', 'return_90d', 'return_180d', 'return_365d']:
            if col in bearish_returns.columns:
                mean_ret = bearish_returns[col].mean()
                median_ret = bearish_returns[col].median()
                win_rate = (bearish_returns[col] > 0).mean() * 100
                print(f"   {col.replace('return_', '').replace('d', ' days')}: Mean={mean_ret:+.1f}%, Median={median_ret:+.1f}%, Win Rate={win_rate:.0f}%")

    # Discount period analysis
    print(f"\n💰 DISCOUNT PERIOD ANALYSIS (when price < realized price)")
    print(f"   Total Discount Periods: {len(discount_periods)}")

    # Filter out ongoing discount periods
    if 'ongoing' in discount_periods.columns:
        completed_discounts = discount_periods[discount_periods['ongoing'] != True]
    else:
        completed_discounts = discount_periods
    if len(completed_discounts) > 0:
        print(f"   Completed Discount Periods: {len(completed_discounts)}")
        print(f"   Average Duration: {completed_discounts['duration_days'].mean():.0f} days")
        print(f"   Longest Duration: {completed_discounts['duration_days'].max():.0f} days")
        print(f"   Deepest Discount: {completed_discounts['max_discount_pct'].min():.1f}%")

    # Historical discount periods
    print(f"\n   Historical Discount Periods:")
    for _, period in discount_periods.iterrows():
        ongoing = " (ONGOING)" if period.get('ongoing', False) else ""
        print(f"   • {period['start_date'].strftime('%Y-%m-%d')} to {period['end_date'].strftime('%Y-%m-%d')}: "
              f"{period['duration_days']} days, Max Discount: {period['max_discount_pct']:.1f}%{ongoing}")

    # Performance after discount periods end
    print(f"\n🚀 PERFORMANCE AFTER DISCOUNT PERIODS END")
    if len(discount_performance) > 0:
        for col in ['return_30d_after', 'return_90d_after', 'return_180d_after', 'return_365d_after']:
            if col in discount_performance.columns:
                data = discount_performance[col].dropna()
                if len(data) > 0:
                    period_name = col.replace('return_', '').replace('d_after', ' days')
                    print(f"   {period_name} after discount ends:")
                    print(f"      Mean Return: {data.mean():+.1f}%")
                    print(f"      Median Return: {data.median():+.1f}%")
                    print(f"      Win Rate: {(data > 0).mean() * 100:.0f}%")
                    print(f"      Best: {data.max():+.1f}%, Worst: {data.min():+.1f}%")

    # Key insights
    print(f"\n💡 KEY INSIGHTS")

    # Calculate time spent in discount
    days_in_discount = (~df['AboveRealized']).sum()
    pct_in_discount = days_in_discount / len(df) * 100
    print(f"   • Bitcoin has traded below realized price {pct_in_discount:.1f}% of the time ({days_in_discount} days)")

    # Average return when buying during discount
    if len(discount_performance) > 0 and 'return_365d_after' in discount_performance.columns:
        avg_1yr = discount_performance['return_365d_after'].mean()
        print(f"   • Average 1-year return after discount period ends: {avg_1yr:+.1f}%")

    # Current status
    current_status = "PREMIUM" if df['AboveRealized'].iloc[-1] else "DISCOUNT"
    print(f"   • Current status: Trading at {current_status} to realized price ({df['PremiumDiscount'].iloc[-1]:+.1f}%)")

    print("\n" + "=" * 80)

def save_detailed_data(df, crossovers, discount_periods, crossover_returns, discount_performance, prefix='btc_realized'):
    """Save detailed data to CSV files for further analysis"""

    # Save main data with realized price
    output_df = df[['PriceUSD', 'RealizedPrice', 'CapMVRVCur', 'PremiumDiscount', 'AboveRealized']].copy()
    output_df.to_csv(f'{prefix}_data.csv')
    print(f"Saved: {prefix}_data.csv")

    # Save crossovers
    if len(crossovers) > 0:
        crossovers.to_csv(f'{prefix}_crossovers.csv', index=False)
        print(f"Saved: {prefix}_crossovers.csv")

    # Save discount periods
    if len(discount_periods) > 0:
        discount_periods.to_csv(f'{prefix}_discount_periods.csv', index=False)
        print(f"Saved: {prefix}_discount_periods.csv")

    # Save crossover returns
    if len(crossover_returns) > 0:
        crossover_returns.to_csv(f'{prefix}_crossover_returns.csv', index=False)
        print(f"Saved: {prefix}_crossover_returns.csv")

    # Save discount performance
    if len(discount_performance) > 0:
        discount_performance.to_csv(f'{prefix}_discount_performance.csv', index=False)
        print(f"Saved: {prefix}_discount_performance.csv")

def main():
    # Load and prepare data
    print("Loading data...")
    df = load_and_prepare_data()
    print(f"Loaded {len(df)} days of data")

    # Identify crossovers
    print("Identifying crossovers...")
    crossovers = identify_crossovers(df)
    print(f"Found {len(crossovers)} crossovers")

    # Identify discount periods
    print("Identifying discount periods...")
    discount_periods = identify_discount_periods(df)
    print(f"Found {len(discount_periods)} discount periods")

    # Calculate forward returns after crossovers
    print("Calculating forward returns...")
    crossover_returns = calculate_forward_returns(df, crossovers)

    # Analyze performance after discount periods
    print("Analyzing discount period performance...")
    discount_performance = analyze_discount_subsequent_performance(df, discount_periods)

    # Print comprehensive report
    print_analysis_report(df, crossovers, discount_periods, crossover_returns, discount_performance)

    # Save detailed data
    print("\nSaving detailed data...")
    save_detailed_data(df, crossovers, discount_periods, crossover_returns, discount_performance)

if __name__ == '__main__':
    main()
