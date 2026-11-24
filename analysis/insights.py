"""What drives bicycle traffic in Freiburg? Charts and numbers for the README.

Run after ``bikecast update``:

    pip install -e ".[analysis]"
    python analysis/insights.py

Writes PNG charts to ``docs/figures`` and prints the numbers quoted in the README.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from bikecast import config

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
WIWILI = 100004595  # Wiwilibrücke, counting since 2013

GREEN, ORANGE, GRAY = "#1f7a4d", "#d9822b", "#b4bab6"
INK, MUTED, GRID = "#1d2420", "#66706a", "#e6e9e4"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "lines.linewidth": 2,
    "figure.facecolor": "white",
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def load() -> pd.DataFrame:
    counts = pd.read_parquet(config.COUNTS_FILE)
    weather = pd.read_parquet(config.WEATHER_FILE)
    df = counts.merge(weather, on="timestamp", how="left")
    local = df["timestamp"].dt.tz_convert(config.TIMEZONE)
    return df.assign(
        local=local,
        date=pd.to_datetime(local.dt.date),
        hour=local.dt.hour,
        weekday=local.dt.day_of_week < 5,
        year=local.dt.year,
        month=local.dt.month,
    )


def subtitle(ax, text: str) -> None:
    ax.text(0, 1.02, text, transform=ax.transAxes, color=MUTED, fontsize=9.5, va="bottom")


def thousands(ax) -> None:
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))


def long_term_trend(df: pd.DataFrame) -> dict:
    daily = df[df["site_id"] == WIWILI].groupby("date")["count"].sum()
    daily = daily.asfreq("D")
    rolling = daily.rolling(365, min_periods=300).mean().dropna()
    yearly = daily.groupby(daily.index.year).mean()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(rolling.index, rolling.values, color=GREEN)
    ax.axvspan(pd.Timestamp("2020-03-16"), pd.Timestamp("2021-05-31"), color=GRID, lw=0)
    ax.text(pd.Timestamp("2020-10-15"), rolling.min() * 1.02, "Pandemic", ha="center",
            color=MUTED, fontsize=9)
    ax.set_ylim(0, rolling.max() * 1.15)
    thousands(ax)
    ax.set_ylabel("bikes per day (365-day average)")
    ax.set_title("Nearly 50 % more cyclists on Wiwilibrücke than in 2013", pad=22)
    subtitle(ax, "Freiburg's busiest bike bridge, average bikes per day over the previous year")
    fig.savefig(OUT / "trend.png")
    plt.close(fig)
    return {"daily_2013": yearly[2013], "daily_2019": yearly[2019],
            "daily_2020": yearly[2020], "daily_2025": yearly[2025]}


def lockdown(df: pd.DataFrame) -> dict:
    """Average weekday in April, before, during and after the first lockdown."""
    april = df[(df["site_id"] == WIWILI) & (df["month"] == 4) & df["weekday"]]
    profiles = {y: april[april["year"] == y].groupby("hour")["count"].mean()
                for y in (2019, 2020, 2025)}

    fig, ax = plt.subplots(figsize=(8, 4))
    style = {2019: (GRAY, "April 2019"), 2020: (ORANGE, "April 2020, lockdown"),
             2025: (GREEN, "April 2025")}
    for year, profile in profiles.items():
        color, label = style[year]
        ax.plot(profile.index, profile.values, color=color, label=label)
    # Direct labels at 13:00, where the three lines are furthest apart.
    for year, offset in ((2025, 45), (2019, -115), (2020, -85)):
        y = profiles[year][13]
        ax.text(13, y + offset, str(year), color=INK, fontsize=9, ha="center")
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_ylim(0, max(p.max() for p in profiles.values()) * 1.2)
    ax.set_ylabel("bikes per hour")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_title("The 2020 lockdown halved the morning rush", pad=22)
    subtitle(ax, "Wiwilibrücke, average weekday in April")
    fig.savefig(OUT / "lockdown.png")
    plt.close(fig)
    p19, p20, p25 = (profiles[y] for y in (2019, 2020, 2025))
    return {"april_day_change_2020": p20.sum() / p19.sum() - 1,
            "april_8h_change_2020": p20[8] / p19[8] - 1,
            "april_17h_change_2020": p20[17] / p19[17] - 1,
            "april_day_change_2025_vs_2019": p25.sum() / p19.sum() - 1}


def rain(df: pd.DataFrame) -> dict:
    """Each daytime hour compared with the median of the same station, month,
    weekday and hour, so season, weekday and time of day cancel out."""
    typical = df.groupby(["site_id", "year", "month", df["local"].dt.day_of_week, "hour"])[
        "count"].transform("median")
    day = df.assign(ratio=df["count"] / typical)
    day = day[(day["hour"].between(7, 19)) & (typical >= 20)].dropna(subset=["precip"])
    buckets = pd.cut(day["precip"], [-0.01, 0, 0.5, 2, 5, 100],
                     labels=["dry", "drizzle\n< 0.5 mm", "light rain\n0.5–2 mm",
                             "rain\n2–5 mm", "heavy rain\n> 5 mm"])
    effect = day.groupby(buckets, observed=True)["ratio"].median()
    change = effect / effect["dry"] - 1
    hours = day.groupby(buckets, observed=True).size()

    shown = change.drop("dry")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.bar(range(len(shown)), shown.values * 100, color=GREEN, width=0.55)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, shown.values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, value * 100 - 1.2,
                f"−{abs(value) * 100:.0f} %", ha="center", va="top", color=INK, fontsize=10,
                fontweight="bold")
    ax.set_xticks(range(len(shown)), shown.index)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylim(shown.min() * 100 - 8, 2)
    ax.set_yticks([0, -10, -20, -30], ["0 %", "−10 %", "−20 %", "−30 %"])
    ax.set_ylabel("cyclists vs. a dry hour")
    ax.set_title("Heavy rain keeps more than a quarter of cyclists at home", pad=36)
    subtitle(ax, "Rain in the same hour, all stations, 7:00–20:00. Compared with dry hours\n"
                 "of the same station, month, weekday and hour.")
    fig.savefig(OUT / "rain.png")
    plt.close(fig)
    return {f"rain_{k.split(chr(10))[0]}": v for k, v in change.items()} | {
        "rain_hours_heavy": int(hours.iloc[-1])}


def week(df: pd.DataFrame) -> dict:
    recent = df[df["year"] == 2025]
    per_day = recent.groupby(["date", "hour", "weekday"])["count"].sum().reset_index()
    profile = per_day.groupby(["weekday", "hour"])["count"].mean().unstack(0)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(profile.index, profile[True], color=GREEN, label="Monday – Friday")
    ax.plot(profile.index, profile[False], color=ORANGE, label="Saturday, Sunday")
    ax.text(12.5, profile[True].max() * 1.05, "morning and evening commute", color=INK,
            fontsize=9, ha="center")
    ax.text(14, profile[False][14] + 230, "weekend peak", color=INK, fontsize=9, ha="center")
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_ylim(0, profile.max().max() * 1.2)
    thousands(ax)
    ax.set_ylabel("bikes per hour, all stations")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_title("A commuter city on weekdays", pad=22)
    subtitle(ax, "Average hour in 2025, all counting stations added up")
    fig.savefig(OUT / "week.png")
    plt.close(fig)
    totals = per_day.groupby(["date", "weekday"])["count"].sum().groupby("weekday").mean()
    return {"weekend_vs_weekday": totals[False] / totals[True] - 1}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    numbers = {}
    for step in (long_term_trend, lockdown, rain, week):
        numbers |= step(df)
    for key, value in numbers.items():
        print(f"{key:32} {value:,.3f}" if isinstance(value, float) else f"{key:32} {value}")


if __name__ == "__main__":
    main()
