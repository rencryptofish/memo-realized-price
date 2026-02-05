#!/usr/bin/env python3
"""
Bitcoin Realized Price Event Study
Case study analysis of periods when price crossed below realized price
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

def load_data():
    """Load and prepare the data"""
    df = pd.read_csv('btc_coinmetrics.csv')
    df['time'] = pd.to_datetime(df['time'])
    df = df.set_index('time')
    df = df[df['PriceUSD'].notna() & df['CapMVRVCur'].notna()]
    df = df[df['CapMVRVCur'] > 0]
    df['RealizedPrice'] = df['PriceUSD'] / df['CapMVRVCur']
    df['PremiumDiscount'] = ((df['PriceUSD'] - df['RealizedPrice']) / df['RealizedPrice']) * 100
    df['AboveRealized'] = df['PriceUSD'] > df['RealizedPrice']
    return df

def identify_significant_discount_periods(df, min_duration=5):
    """Identify significant discount periods (at least min_duration days)"""
    discount_periods = []
    in_discount = False
    start_date = None
    start_price = None
    start_realized = None
    min_discount = 0
    max_discount_date = None
    lowest_price = None

    for i in range(len(df)):
        is_discount = not df['AboveRealized'].iloc[i]
        discount_pct = df['PremiumDiscount'].iloc[i]
        current_price = df['PriceUSD'].iloc[i]

        if is_discount and not in_discount:
            in_discount = True
            start_date = df.index[i]
            start_price = current_price
            start_realized = df['RealizedPrice'].iloc[i]
            min_discount = discount_pct
            max_discount_date = df.index[i]
            lowest_price = current_price
        elif is_discount and in_discount:
            if discount_pct < min_discount:
                min_discount = discount_pct
                max_discount_date = df.index[i]
            if current_price < lowest_price:
                lowest_price = current_price
        elif not is_discount and in_discount:
            in_discount = False
            end_date = df.index[i-1] if i > 0 else df.index[i]
            duration = (end_date - start_date).days

            if duration >= min_duration:
                discount_periods.append({
                    'start_date': start_date,
                    'end_date': end_date,
                    'crossover_date': df.index[i],  # Date when price crossed back above
                    'duration_days': duration,
                    'start_price': start_price,
                    'end_price': df['PriceUSD'].iloc[i-1] if i > 0 else df['PriceUSD'].iloc[i],
                    'crossover_price': df['PriceUSD'].iloc[i],
                    'lowest_price': lowest_price,
                    'start_realized': start_realized,
                    'max_discount_pct': min_discount,
                    'max_discount_date': max_discount_date,
                    'drawdown_from_entry': ((lowest_price - start_price) / start_price) * 100
                })

    return pd.DataFrame(discount_periods)

def calculate_event_returns(df, discount_periods, days_before=30, days_after=365):
    """Calculate aligned returns around discount events"""
    all_events = []

    for idx, period in discount_periods.iterrows():
        crossover_date = period['crossover_date']

        # Get data window around the crossover (when price exits discount)
        start_window = crossover_date - timedelta(days=days_before + period['duration_days'])
        end_window = crossover_date + timedelta(days=days_after)

        mask = (df.index >= start_window) & (df.index <= end_window)
        window_data = df[mask].copy()

        if len(window_data) < 10:
            continue

        # Normalize price to crossover price = 100
        crossover_price = period['crossover_price']
        window_data['NormalizedPrice'] = (window_data['PriceUSD'] / crossover_price) * 100

        # Calculate days relative to crossover
        window_data['DaysFromCrossover'] = (window_data.index - crossover_date).days

        event_data = {
            'period_idx': idx,
            'start_date': period['start_date'],
            'end_date': period['end_date'],
            'crossover_date': crossover_date,
            'duration': period['duration_days'],
            'max_discount': period['max_discount_pct'],
            'data': window_data[['NormalizedPrice', 'DaysFromCrossover', 'PriceUSD', 'RealizedPrice', 'PremiumDiscount']]
        }
        all_events.append(event_data)

    return all_events

def plot_price_vs_realized_overview(df, discount_periods):
    """Plot 1: Overview of price vs realized price with discount periods highlighted"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12), height_ratios=[2, 1])

    # Filter to post-2012 for cleaner visualization
    df_plot = df[df.index >= '2012-01-01']

    # Plot price and realized price (log scale)
    ax1.semilogy(df_plot.index, df_plot['PriceUSD'], 'b-', linewidth=1.5, label='BTC Price', alpha=0.9)
    ax1.semilogy(df_plot.index, df_plot['RealizedPrice'], 'orange', linewidth=1.5, label='Realized Price', alpha=0.9)

    # Highlight discount periods
    for _, period in discount_periods.iterrows():
        if period['start_date'] >= pd.Timestamp('2012-01-01'):
            ax1.axvspan(period['start_date'], period['end_date'], alpha=0.3, color='red', label='_nolegend_')

    ax1.set_ylabel('Price (USD, Log Scale)')
    ax1.set_title('Bitcoin Price vs Realized Price with Discount Periods Highlighted', fontsize=16, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)

    # Plot premium/discount percentage
    ax2.fill_between(df_plot.index, 0, df_plot['PremiumDiscount'],
                     where=df_plot['PremiumDiscount'] >= 0, color='green', alpha=0.5, label='Premium')
    ax2.fill_between(df_plot.index, 0, df_plot['PremiumDiscount'],
                     where=df_plot['PremiumDiscount'] < 0, color='red', alpha=0.5, label='Discount')
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax2.set_ylabel('Premium/Discount (%)')
    ax2.set_xlabel('Date')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-70, 200)

    plt.tight_layout()
    plt.savefig('chart1_price_vs_realized_overview.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: chart1_price_vs_realized_overview.png")

def plot_discount_periods_summary(discount_periods):
    """Plot 2: Summary of all discount periods - duration and max drawdown"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Prepare labels
    labels = [f"{p['start_date'].strftime('%Y-%m')}" for _, p in discount_periods.iterrows()]

    # Plot 1: Duration of each discount period
    ax1 = axes[0, 0]
    colors = plt.cm.Reds(np.linspace(0.3, 0.9, len(discount_periods)))
    bars1 = ax1.bar(range(len(discount_periods)), discount_periods['duration_days'], color=colors)
    ax1.set_xticks(range(len(discount_periods)))
    ax1.set_xticklabels(labels, rotation=45, ha='right')
    ax1.set_ylabel('Days Below Realized Price')
    ax1.set_title('Duration of Each Discount Period', fontsize=14, fontweight='bold')
    ax1.axhline(y=discount_periods['duration_days'].mean(), color='blue', linestyle='--',
                label=f'Average: {discount_periods["duration_days"].mean():.0f} days')
    ax1.legend()

    # Add value labels on bars
    for bar, val in zip(bars1, discount_periods['duration_days']):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, f'{val:.0f}',
                ha='center', va='bottom', fontsize=9)

    # Plot 2: Max discount percentage
    ax2 = axes[0, 1]
    bars2 = ax2.bar(range(len(discount_periods)), discount_periods['max_discount_pct'].abs(), color=colors)
    ax2.set_xticks(range(len(discount_periods)))
    ax2.set_xticklabels(labels, rotation=45, ha='right')
    ax2.set_ylabel('Max Discount Below Realized (%)')
    ax2.set_title('Maximum Discount During Each Period', fontsize=14, fontweight='bold')
    ax2.axhline(y=discount_periods['max_discount_pct'].abs().mean(), color='blue', linestyle='--',
                label=f'Average: {discount_periods["max_discount_pct"].abs().mean():.1f}%')
    ax2.legend()

    for bar, val in zip(bars2, discount_periods['max_discount_pct'].abs()):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.1f}%',
                ha='center', va='bottom', fontsize=9)

    # Plot 3: Scatter - Duration vs Max Discount
    ax3 = axes[1, 0]
    scatter = ax3.scatter(discount_periods['duration_days'], discount_periods['max_discount_pct'].abs(),
                         s=100, c=range(len(discount_periods)), cmap='coolwarm', alpha=0.7, edgecolors='black')

    # Add labels for each point
    for i, (_, row) in enumerate(discount_periods.iterrows()):
        ax3.annotate(row['start_date'].strftime('%Y-%m'),
                    (row['duration_days'], abs(row['max_discount_pct'])),
                    textcoords="offset points", xytext=(5, 5), fontsize=8)

    ax3.set_xlabel('Duration (Days)')
    ax3.set_ylabel('Max Discount (%)')
    ax3.set_title('Duration vs Max Discount Correlation', fontsize=14, fontweight='bold')

    # Plot 4: Price drawdown from entry
    ax4 = axes[1, 1]
    bars4 = ax4.bar(range(len(discount_periods)), discount_periods['drawdown_from_entry'].abs(), color=colors)
    ax4.set_xticks(range(len(discount_periods)))
    ax4.set_xticklabels(labels, rotation=45, ha='right')
    ax4.set_ylabel('Max Price Drawdown from Entry (%)')
    ax4.set_title('Maximum Price Drawdown During Each Discount Period', fontsize=14, fontweight='bold')

    for bar, val in zip(bars4, discount_periods['drawdown_from_entry'].abs()):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.1f}%',
                ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig('chart2_discount_periods_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: chart2_discount_periods_summary.png")

def plot_event_study_returns(df, events, discount_periods):
    """Plot 3: Event study - normalized returns after crossing back above realized price"""
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    # Plot 1: Individual event paths (normalized to crossover = 100)
    ax1 = axes[0, 0]
    colors = plt.cm.tab10(np.linspace(0, 1, len(events)))

    for i, event in enumerate(events):
        data = event['data']
        label = f"{event['start_date'].strftime('%Y-%m')} ({event['duration']}d, {event['max_discount']:.0f}%)"
        ax1.semilogy(data['DaysFromCrossover'], data['NormalizedPrice'],
                color=colors[i], linewidth=1.5, alpha=0.7, label=label)

    ax1.axvline(x=0, color='black', linestyle='--', linewidth=2, label='Crossover (Exit Discount)')
    ax1.axhline(y=100, color='gray', linestyle=':', linewidth=1)
    ax1.set_xlabel('Days from Crossover (Price Exits Discount)')
    ax1.set_ylabel('Normalized Price (Crossover = 100, Log Scale)')
    ax1.set_title('Price Paths Around Each Discount Period Exit (Log Scale)', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=8)
    ax1.set_xlim(-100, 365)
    ax1.set_ylim(30, 2000)
    ax1.grid(True, alpha=0.3, which='both')

    # Plot 2: Average path with confidence bands
    ax2 = axes[0, 1]

    # Align all events by days from crossover
    all_days = range(-60, 366)
    aligned_returns = []

    for event in events:
        data = event['data']
        event_returns = {}
        for _, row in data.iterrows():
            day = int(row['DaysFromCrossover'])
            if day in all_days:
                event_returns[day] = row['NormalizedPrice']
        aligned_returns.append(event_returns)

    # Calculate mean and std for each day
    mean_returns = []
    std_returns = []
    valid_days = []

    for day in all_days:
        day_values = [er.get(day) for er in aligned_returns if er.get(day) is not None]
        if len(day_values) >= 3:
            mean_returns.append(np.mean(day_values))
            std_returns.append(np.std(day_values))
            valid_days.append(day)

    mean_returns = np.array(mean_returns)
    std_returns = np.array(std_returns)
    valid_days = np.array(valid_days)

    ax2.semilogy(valid_days, mean_returns, 'b-', linewidth=2.5, label='Average Path')
    ax2.fill_between(valid_days, mean_returns - std_returns, mean_returns + std_returns,
                    alpha=0.3, color='blue', label='±1 Std Dev')
    ax2.axvline(x=0, color='black', linestyle='--', linewidth=2)
    ax2.axhline(y=100, color='gray', linestyle=':', linewidth=1)
    ax2.set_xlabel('Days from Crossover')
    ax2.set_ylabel('Normalized Price (Crossover = 100, Log Scale)')
    ax2.set_title('Average Price Path with Confidence Bands (Log Scale)', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.set_ylim(30, 2000)
    ax2.grid(True, alpha=0.3, which='both')

    # Plot 3: Returns at specific intervals
    ax3 = axes[1, 0]
    intervals = [30, 90, 180, 365]
    returns_data = {interval: [] for interval in intervals}

    for event in events:
        data = event['data']
        crossover_val = 100  # Normalized
        for interval in intervals:
            future_data = data[data['DaysFromCrossover'] == interval]
            if len(future_data) > 0:
                future_val = future_data['NormalizedPrice'].values[0]
                returns_data[interval].append(future_val - 100)

    positions = range(len(intervals))
    bp = ax3.boxplot([returns_data[i] for i in intervals], positions=positions, widths=0.6, patch_artist=True)

    colors_box = ['lightblue', 'lightgreen', 'lightyellow', 'lightcoral']
    for patch, color in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color)

    # Add scatter points
    for i, interval in enumerate(intervals):
        y = returns_data[interval]
        x = np.random.normal(i, 0.04, size=len(y))
        ax3.scatter(x, y, alpha=0.6, s=50, zorder=3)

    ax3.set_xticks(positions)
    ax3.set_xticklabels([f'{i} Days' for i in intervals])
    ax3.set_ylabel('Return from Crossover (%)')
    ax3.set_title('Distribution of Returns at Different Intervals After Exiting Discount', fontsize=14, fontweight='bold')
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax3.grid(True, alpha=0.3, axis='y')

    # Add mean/median annotations
    for i, interval in enumerate(intervals):
        if returns_data[interval]:
            mean_val = np.mean(returns_data[interval])
            median_val = np.median(returns_data[interval])
            ax3.annotate(f'Mean: {mean_val:.0f}%\nMedian: {median_val:.0f}%',
                        xy=(i, max(returns_data[interval]) + 20), ha='center', fontsize=9)

    # Plot 4: Win rate and statistics table
    ax4 = axes[1, 1]
    ax4.axis('off')

    # Calculate statistics
    stats_data = []
    for interval in intervals:
        if returns_data[interval]:
            wins = sum(1 for r in returns_data[interval] if r > 0)
            total = len(returns_data[interval])
            stats_data.append([
                f'{interval} Days',
                f'{np.mean(returns_data[interval]):.1f}%',
                f'{np.median(returns_data[interval]):.1f}%',
                f'{min(returns_data[interval]):.1f}%',
                f'{max(returns_data[interval]):.1f}%',
                f'{wins}/{total} ({100*wins/total:.0f}%)'
            ])

    table = ax4.table(cellText=stats_data,
                     colLabels=['Period', 'Mean Return', 'Median Return', 'Min', 'Max', 'Win Rate'],
                     cellLoc='center',
                     loc='center',
                     colWidths=[0.15, 0.17, 0.17, 0.15, 0.15, 0.21])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)

    # Style header
    for i in range(6):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(color='white', fontweight='bold')

    ax4.set_title('Returns After Exiting Discount Period - Statistics Summary', fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig('chart3_event_study_returns.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: chart3_event_study_returns.png")

def plot_individual_case_studies(df, events):
    """Plot 4: Detailed case studies of major discount periods"""
    # Select the most significant events (longest/deepest)
    significant_events = sorted(events, key=lambda x: x['duration'], reverse=True)[:6]

    fig, axes = plt.subplots(3, 2, figsize=(18, 18))
    axes = axes.flatten()

    for i, event in enumerate(significant_events):
        ax = axes[i]
        data = event['data'].copy()

        # Get extended window
        start_plot = event['start_date'] - timedelta(days=30)
        end_plot = event['crossover_date'] + timedelta(days=180)

        mask = (df.index >= start_plot) & (df.index <= end_plot)
        plot_data = df[mask]

        # Plot price and realized price
        ax.plot(plot_data.index, plot_data['PriceUSD'], 'b-', linewidth=2, label='BTC Price')
        ax.plot(plot_data.index, plot_data['RealizedPrice'], 'orange', linewidth=2, label='Realized Price')

        # Highlight discount period
        ax.axvspan(event['start_date'], event['end_date'], alpha=0.3, color='red', label='Discount Period')

        # Mark key points
        ax.axvline(x=event['start_date'], color='red', linestyle='--', alpha=0.7)
        ax.axvline(x=event['crossover_date'], color='green', linestyle='--', alpha=0.7)

        # Calculate returns
        crossover_price = df.loc[event['crossover_date'], 'PriceUSD'] if event['crossover_date'] in df.index else None

        # Add annotations
        title_text = f"Case Study: {event['start_date'].strftime('%Y-%m-%d')}"
        subtitle = f"Duration: {event['duration']} days | Max Discount: {event['max_discount']:.1f}%"

        ax.set_title(f"{title_text}\n{subtitle}", fontsize=12, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Price (USD)')
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3)

        # Format dates
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    plt.suptitle('Individual Case Studies: Major Discount Periods', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('chart4_individual_case_studies.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: chart4_individual_case_studies.png")

def plot_cumulative_returns_comparison(df, events):
    """Plot 5: Compare cumulative returns after each event"""
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # Plot 1: 1-year cumulative returns
    ax1 = axes[0]
    colors = plt.cm.viridis(np.linspace(0, 1, len(events)))

    for i, event in enumerate(events):
        data = event['data']
        post_crossover = data[data['DaysFromCrossover'] >= 0].copy()
        if len(post_crossover) > 0:
            # Calculate cumulative return from crossover
            post_crossover['CumReturn'] = post_crossover['NormalizedPrice'] - 100
            ax1.plot(post_crossover['DaysFromCrossover'], post_crossover['CumReturn'],
                    color=colors[i], linewidth=1.5, alpha=0.7,
                    label=f"{event['start_date'].strftime('%Y-%m')} ({event['max_discount']:.0f}%)")

    ax1.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax1.axhline(y=100, color='gray', linestyle=':', alpha=0.5, label='100% gain')
    ax1.set_xlabel('Days After Exiting Discount')
    ax1.set_ylabel('Cumulative Return (%)')
    ax1.set_title('Cumulative Returns After Exiting Each Discount Period', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=8, ncol=2)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 365)

    # Plot 2: Heatmap of returns by event and time
    ax2 = axes[1]

    # Create return matrix
    time_intervals = [7, 14, 30, 60, 90, 120, 180, 270, 365]
    return_matrix = []
    event_labels = []

    for event in events:
        data = event['data']
        event_returns = []
        for interval in time_intervals:
            future_data = data[data['DaysFromCrossover'] == interval]
            if len(future_data) > 0:
                ret = future_data['NormalizedPrice'].values[0] - 100
                event_returns.append(ret)
            else:
                event_returns.append(np.nan)
        return_matrix.append(event_returns)
        event_labels.append(f"{event['start_date'].strftime('%Y-%m')}")

    return_matrix = np.array(return_matrix)

    # Create heatmap
    im = ax2.imshow(return_matrix, cmap='RdYlGn', aspect='auto', vmin=-50, vmax=200)

    # Set ticks
    ax2.set_xticks(range(len(time_intervals)))
    ax2.set_xticklabels([f'{d}d' for d in time_intervals])
    ax2.set_yticks(range(len(event_labels)))
    ax2.set_yticklabels(event_labels)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax2)
    cbar.set_label('Return (%)')

    # Add text annotations
    for i in range(len(event_labels)):
        for j in range(len(time_intervals)):
            val = return_matrix[i, j]
            if not np.isnan(val):
                color = 'white' if abs(val) > 100 else 'black'
                ax2.text(j, i, f'{val:.0f}%', ha='center', va='center', color=color, fontsize=8)

    ax2.set_xlabel('Days After Exit')
    ax2.set_ylabel('Discount Period')
    ax2.set_title('Returns Heatmap: Each Event vs Time Horizon', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig('chart5_cumulative_returns_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: chart5_cumulative_returns_comparison.png")

def plot_summary_insights(df, discount_periods, events):
    """Plot 6: Summary dashboard with key insights"""
    fig = plt.figure(figsize=(18, 14))

    # Create grid
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # Plot 1: Distribution of discount depths
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(discount_periods['max_discount_pct'].abs(), bins=10, color='coral', edgecolor='black', alpha=0.7)
    ax1.axvline(x=discount_periods['max_discount_pct'].abs().mean(), color='blue', linestyle='--',
                label=f'Mean: {discount_periods["max_discount_pct"].abs().mean():.1f}%')
    ax1.axvline(x=discount_periods['max_discount_pct'].abs().median(), color='green', linestyle='--',
                label=f'Median: {discount_periods["max_discount_pct"].abs().median():.1f}%')
    ax1.set_xlabel('Max Discount (%)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Distribution of Maximum Discounts', fontweight='bold')
    ax1.legend()

    # Plot 2: Distribution of durations
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(discount_periods['duration_days'], bins=10, color='steelblue', edgecolor='black', alpha=0.7)
    ax2.axvline(x=discount_periods['duration_days'].mean(), color='red', linestyle='--',
                label=f'Mean: {discount_periods["duration_days"].mean():.0f} days')
    ax2.set_xlabel('Duration (Days)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Distribution of Discount Durations', fontweight='bold')
    ax2.legend()

    # Plot 3: Timeline of events
    ax3 = fig.add_subplot(gs[0, 2])
    years = [p['start_date'].year for _, p in discount_periods.iterrows()]
    year_counts = pd.Series(years).value_counts().sort_index()
    ax3.bar(year_counts.index, year_counts.values, color='teal', edgecolor='black', alpha=0.7)
    ax3.set_xlabel('Year')
    ax3.set_ylabel('Number of Discount Periods')
    ax3.set_title('Discount Periods by Year', fontweight='bold')

    # Plot 4: Relationship between discount depth and subsequent returns
    ax4 = fig.add_subplot(gs[1, :2])

    returns_180d = []
    max_discounts = []

    for event in events:
        data = event['data']
        ret_data = data[data['DaysFromCrossover'] == 180]
        if len(ret_data) > 0:
            returns_180d.append(ret_data['NormalizedPrice'].values[0] - 100)
            max_discounts.append(abs(event['max_discount']))

    if returns_180d:
        scatter = ax4.scatter(max_discounts, returns_180d, s=100, c='purple', alpha=0.6, edgecolors='black')

        # Add trend line
        z = np.polyfit(max_discounts, returns_180d, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(max_discounts), max(max_discounts), 100)
        ax4.plot(x_line, p(x_line), 'r--', alpha=0.8, label=f'Trend (slope: {z[0]:.2f})')

        # Annotate points
        for i, event in enumerate(events):
            if i < len(returns_180d):
                ax4.annotate(event['start_date'].strftime('%Y-%m'),
                            (max_discounts[i], returns_180d[i]),
                            textcoords="offset points", xytext=(5, 5), fontsize=8)

    ax4.set_xlabel('Maximum Discount Below Realized (%)')
    ax4.set_ylabel('180-Day Return After Exit (%)')
    ax4.set_title('Deeper Discounts → Better Subsequent Returns?', fontsize=14, fontweight='bold')
    ax4.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # Plot 5: Key statistics summary
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis('off')

    # Calculate key stats
    total_days = len(df)
    days_in_discount = (~df['AboveRealized']).sum()
    pct_discount = 100 * days_in_discount / total_days

    stats_text = f"""
    KEY STATISTICS
    ══════════════════════════════

    Total Discount Periods: {len(discount_periods)}

    Days Below Realized: {days_in_discount:,}
    Percentage of Time: {pct_discount:.1f}%

    Average Duration: {discount_periods['duration_days'].mean():.0f} days
    Longest Duration: {discount_periods['duration_days'].max():.0f} days

    Average Max Discount: {discount_periods['max_discount_pct'].abs().mean():.1f}%
    Deepest Discount: {discount_periods['max_discount_pct'].abs().max():.1f}%

    Current MVRV: {df['CapMVRVCur'].iloc[-1]:.2f}
    Current Premium: {df['PremiumDiscount'].iloc[-1]:.1f}%
    """

    ax5.text(0.1, 0.5, stats_text, transform=ax5.transAxes, fontsize=12,
            verticalalignment='center', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))

    # Plot 6: Buy signal effectiveness
    ax6 = fig.add_subplot(gs[2, :])

    # Calculate returns for different scenarios
    scenarios = ['Bought at Discount Entry', 'Bought at Max Discount', 'Bought at Discount Exit']
    periods_plot = [30, 90, 180, 365]

    scenario_returns = {s: {p: [] for p in periods_plot} for s in scenarios}

    for _, period in discount_periods.iterrows():
        for holding_period in periods_plot:
            # Entry returns
            entry_date = period['start_date']
            future_date = entry_date + timedelta(days=holding_period)
            if future_date in df.index:
                entry_price = period['start_price']
                future_price = df.loc[future_date, 'PriceUSD']
                scenario_returns['Bought at Discount Entry'][holding_period].append(
                    100 * (future_price - entry_price) / entry_price)

            # Max discount returns
            max_disc_date = period['max_discount_date']
            future_date = max_disc_date + timedelta(days=holding_period)
            if future_date in df.index and max_disc_date in df.index:
                entry_price = df.loc[max_disc_date, 'PriceUSD']
                future_price = df.loc[future_date, 'PriceUSD']
                scenario_returns['Bought at Max Discount'][holding_period].append(
                    100 * (future_price - entry_price) / entry_price)

            # Exit returns
            if 'crossover_date' in period and pd.notna(period.get('crossover_date')):
                exit_date = period['crossover_date']
                future_date = exit_date + timedelta(days=holding_period)
                if future_date in df.index:
                    entry_price = period['crossover_price']
                    future_price = df.loc[future_date, 'PriceUSD']
                    scenario_returns['Bought at Discount Exit'][holding_period].append(
                        100 * (future_price - entry_price) / entry_price)

    # Plot grouped bars
    x = np.arange(len(periods_plot))
    width = 0.25

    colors_bar = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    for i, scenario in enumerate(scenarios):
        means = [np.mean(scenario_returns[scenario][p]) if scenario_returns[scenario][p] else 0
                for p in periods_plot]
        ax6.bar(x + i*width, means, width, label=scenario, color=colors_bar[i], edgecolor='black', alpha=0.8)

    ax6.set_xticks(x + width)
    ax6.set_xticklabels([f'{p} Days' for p in periods_plot])
    ax6.set_ylabel('Average Return (%)')
    ax6.set_title('Comparing Entry Points: When to Buy During Discount Periods?', fontsize=14, fontweight='bold')
    ax6.legend()
    ax6.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax6.grid(True, alpha=0.3, axis='y')

    plt.suptitle('Bitcoin Realized Price Event Study - Summary Dashboard', fontsize=18, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('chart6_summary_insights.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: chart6_summary_insights.png")

def identify_all_crossovers(df):
    """Identify all crossover points (both bullish and bearish)"""
    crossovers = []

    for i in range(1, len(df)):
        prev_above = df['AboveRealized'].iloc[i-1]
        curr_above = df['AboveRealized'].iloc[i]

        if prev_above and not curr_above:
            # Bearish crossover - price crosses below realized
            crossovers.append({
                'date': df.index[i],
                'type': 'bearish',
                'price': df['PriceUSD'].iloc[i],
                'realized_price': df['RealizedPrice'].iloc[i],
                'premium_discount': df['PremiumDiscount'].iloc[i]
            })
        elif not prev_above and curr_above:
            # Bullish crossover - price crosses above realized
            crossovers.append({
                'date': df.index[i],
                'type': 'bullish',
                'price': df['PriceUSD'].iloc[i],
                'realized_price': df['RealizedPrice'].iloc[i],
                'premium_discount': df['PremiumDiscount'].iloc[i]
            })

    return pd.DataFrame(crossovers)

def plot_price_minus_realized_event_study(df, days_before=90, days_after=365):
    """Plot 7: Event study of price - realized price spread around crossover points"""

    # Identify all crossovers
    crossovers = identify_all_crossovers(df)

    # Separate bullish and bearish
    bullish_crossovers = crossovers[crossovers['type'] == 'bullish']
    bearish_crossovers = crossovers[crossovers['type'] == 'bearish']

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    # Helper function to get event data
    def get_spread_paths(crossover_df, label_prefix):
        paths = []
        for _, row in crossover_df.iterrows():
            crossover_date = row['date']
            start_window = crossover_date - timedelta(days=days_before)
            end_window = crossover_date + timedelta(days=days_after)

            mask = (df.index >= start_window) & (df.index <= end_window)
            window_data = df[mask].copy()

            if len(window_data) < 30:
                continue

            window_data['DaysFromCrossover'] = (window_data.index - crossover_date).days

            paths.append({
                'date': crossover_date,
                'data': window_data[['PremiumDiscount', 'DaysFromCrossover', 'PriceUSD', 'RealizedPrice']]
            })
        return paths

    bullish_paths = get_spread_paths(bullish_crossovers, 'Bullish')
    bearish_paths = get_spread_paths(bearish_crossovers, 'Bearish')

    # Plot 1: Individual paths for BEARISH crossovers (entering discount)
    ax1 = axes[0, 0]
    colors = plt.cm.Reds(np.linspace(0.3, 0.9, len(bearish_paths)))

    for i, path in enumerate(bearish_paths):
        data = path['data']
        label = path['date'].strftime('%Y-%m-%d')
        ax1.plot(data['DaysFromCrossover'], data['PremiumDiscount'],
                color=colors[i], linewidth=1, alpha=0.6, label=label if i < 10 else '_nolegend_')

    ax1.axvline(x=0, color='black', linestyle='--', linewidth=2)
    ax1.axhline(y=0, color='gray', linestyle='-', linewidth=1.5)
    ax1.fill_between([-days_before, days_after], -100, 0, alpha=0.1, color='red')
    ax1.set_xlabel('Days from Crossover')
    ax1.set_ylabel('Price - Realized Price (% of Realized)')
    ax1.set_title('BEARISH Crossovers (Price Drops Below Realized)', fontsize=14, fontweight='bold', color='darkred')
    ax1.set_xlim(-days_before, days_after)
    ax1.set_ylim(-70, 150)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left', fontsize=7, ncol=2)

    # Plot 2: Individual paths for BULLISH crossovers (exiting discount)
    ax2 = axes[0, 1]
    colors = plt.cm.Greens(np.linspace(0.3, 0.9, len(bullish_paths)))

    for i, path in enumerate(bullish_paths):
        data = path['data']
        label = path['date'].strftime('%Y-%m-%d')
        ax2.plot(data['DaysFromCrossover'], data['PremiumDiscount'],
                color=colors[i], linewidth=1, alpha=0.6, label=label if i < 10 else '_nolegend_')

    ax2.axvline(x=0, color='black', linestyle='--', linewidth=2)
    ax2.axhline(y=0, color='gray', linestyle='-', linewidth=1.5)
    ax2.fill_between([-days_before, days_after], -100, 0, alpha=0.1, color='red')
    ax2.set_xlabel('Days from Crossover')
    ax2.set_ylabel('Price - Realized Price (% of Realized)')
    ax2.set_title('BULLISH Crossovers (Price Rises Above Realized)', fontsize=14, fontweight='bold', color='darkgreen')
    ax2.set_xlim(-days_before, days_after)
    ax2.set_ylim(-70, 150)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper left', fontsize=7, ncol=2)

    # Plot 3: Average paths comparison
    ax3 = axes[1, 0]

    def calculate_average_path(paths, all_days):
        aligned_spreads = []
        for path in paths:
            data = path['data']
            spread_dict = {}
            for _, row in data.iterrows():
                day = int(row['DaysFromCrossover'])
                if day in all_days:
                    spread_dict[day] = row['PremiumDiscount']
            aligned_spreads.append(spread_dict)

        mean_spreads = []
        std_spreads = []
        valid_days = []

        for day in all_days:
            day_values = [s.get(day) for s in aligned_spreads if s.get(day) is not None]
            if len(day_values) >= 3:
                mean_spreads.append(np.mean(day_values))
                std_spreads.append(np.std(day_values))
                valid_days.append(day)

        return np.array(valid_days), np.array(mean_spreads), np.array(std_spreads)

    all_days = range(-days_before, days_after + 1)

    # Calculate average for bearish
    bear_days, bear_mean, bear_std = calculate_average_path(bearish_paths, all_days)
    ax3.plot(bear_days, bear_mean, 'r-', linewidth=2.5, label='Bearish Crossover (avg)')
    ax3.fill_between(bear_days, bear_mean - bear_std, bear_mean + bear_std, alpha=0.2, color='red')

    # Calculate average for bullish
    bull_days, bull_mean, bull_std = calculate_average_path(bullish_paths, all_days)
    ax3.plot(bull_days, bull_mean, 'g-', linewidth=2.5, label='Bullish Crossover (avg)')
    ax3.fill_between(bull_days, bull_mean - bull_std, bull_mean + bull_std, alpha=0.2, color='green')

    ax3.axvline(x=0, color='black', linestyle='--', linewidth=2, label='Crossover Point')
    ax3.axhline(y=0, color='gray', linestyle='-', linewidth=1.5)
    ax3.fill_between([-days_before, days_after], -100, 0, alpha=0.05, color='red')
    ax3.set_xlabel('Days from Crossover')
    ax3.set_ylabel('Price - Realized Price (% of Realized)')
    ax3.set_title('Average Spread Paths: Bullish vs Bearish Crossovers', fontsize=14, fontweight='bold')
    ax3.set_xlim(-days_before, days_after)
    ax3.set_ylim(-50, 100)
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.3)

    # Plot 4: Statistics table
    ax4 = axes[1, 1]
    ax4.axis('off')

    # Calculate statistics at key intervals
    intervals = [-90, -60, -30, 0, 30, 90, 180, 365]

    def get_spread_at_day(paths, day):
        values = []
        for path in paths:
            data = path['data']
            day_data = data[data['DaysFromCrossover'] == day]
            if len(day_data) > 0:
                values.append(day_data['PremiumDiscount'].values[0])
        return values

    stats_data = []
    for day in intervals:
        bearish_vals = get_spread_at_day(bearish_paths, day)
        bullish_vals = get_spread_at_day(bullish_paths, day)

        bear_mean = np.mean(bearish_vals) if bearish_vals else np.nan
        bull_mean = np.mean(bullish_vals) if bullish_vals else np.nan

        day_label = f"Day {day:+d}" if day != 0 else "Day 0 (Crossover)"
        stats_data.append([
            day_label,
            f'{bear_mean:.1f}%' if not np.isnan(bear_mean) else 'N/A',
            f'{bull_mean:.1f}%' if not np.isnan(bull_mean) else 'N/A',
        ])

    table = ax4.table(cellText=stats_data,
                     colLabels=['Day', 'Bearish Crossover\n(Avg Spread)', 'Bullish Crossover\n(Avg Spread)'],
                     cellLoc='center',
                     loc='center',
                     colWidths=[0.35, 0.35, 0.35])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2.0)

    # Style header
    for i in range(3):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(color='white', fontweight='bold')

    # Color code the data cells
    for row_idx in range(1, len(stats_data) + 1):
        for col_idx in range(1, 3):
            cell_text = stats_data[row_idx-1][col_idx]
            if cell_text != 'N/A':
                val = float(cell_text.replace('%', ''))
                if val < 0:
                    table[(row_idx, col_idx)].set_facecolor('#FFCCCB')
                else:
                    table[(row_idx, col_idx)].set_facecolor('#90EE90')

    ax4.set_title('Average Premium/Discount at Key Intervals', fontsize=14, fontweight='bold', pad=20)

    # Add summary stats
    summary_text = f"""
    Total Bearish Crossovers: {len(bearish_crossovers)}
    Total Bullish Crossovers: {len(bullish_crossovers)}

    Window: {days_before} days before to {days_after} days after
    """
    ax4.text(0.5, -0.1, summary_text, transform=ax4.transAxes, fontsize=10,
            ha='center', va='top', fontfamily='monospace')

    plt.suptitle('Event Study: Price - Realized Price Spread Around Crossover Points',
                 fontsize=18, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('chart7_spread_event_study.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: chart7_spread_event_study.png")


def main():
    print("Loading data...")
    df = load_data()

    print("Identifying significant discount periods (≥5 days)...")
    discount_periods = identify_significant_discount_periods(df, min_duration=5)
    print(f"Found {len(discount_periods)} significant discount periods")

    print("Calculating event returns...")
    events = calculate_event_returns(df, discount_periods)
    print(f"Processed {len(events)} events with sufficient data")

    print("\nGenerating charts...")
    print("-" * 50)

    plot_price_vs_realized_overview(df, discount_periods)
    plot_discount_periods_summary(discount_periods)
    plot_event_study_returns(df, events, discount_periods)
    plot_individual_case_studies(df, events)
    plot_cumulative_returns_comparison(df, events)
    plot_summary_insights(df, discount_periods, events)
    plot_price_minus_realized_event_study(df, days_before=90, days_after=365)

    print("-" * 50)
    print("\nAll charts generated successfully!")
    print("\nGenerated files:")
    print("  1. chart1_price_vs_realized_overview.png - Overview with highlighted discount periods")
    print("  2. chart2_discount_periods_summary.png - Duration and max drawdown for each period")
    print("  3. chart3_event_study_returns.png - Returns analysis after exiting discount")
    print("  4. chart4_individual_case_studies.png - Detailed case studies of major events")
    print("  5. chart5_cumulative_returns_comparison.png - Cumulative returns and heatmap")
    print("  6. chart6_summary_insights.png - Summary dashboard with key statistics")
    print("  7. chart7_spread_event_study.png - Price-Realized spread around crossovers")

if __name__ == '__main__':
    main()
