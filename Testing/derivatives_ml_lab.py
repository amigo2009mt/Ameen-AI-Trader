from __future__ import annotations

import csv
import json
import math
import random
import statistics
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PRICE_FILE = PROJECT_ROOT / "Data" / "btc_15m_candles.csv"
DERIVATIVES_FILE = (
    PROJECT_ROOT / "Data" / "btc_derivatives_15m.csv"
)

REPORTS_FOLDER = PROJECT_ROOT / "Reports"
SUMMARY_FILE = (
    REPORTS_FOLDER / "derivatives_ml_summary.json"
)
CANDIDATES_FILE = (
    REPORTS_FOLDER / "derivatives_ml_candidates.csv"
)
FINAL_TRADES_FILE = (
    REPORTS_FOLDER / "derivatives_ml_final_trades.csv"
)

INITIAL_CAPITAL = 10_000.0
POSITION_PERCENT = 20.0
FEE_RATE_PER_SIDE = 0.001
SLIPPAGE_RATE = 0.0002

FINAL_HOLDOUT_DAYS = 90
WALK_FORWARD_FOLDS = 5
EPOCHS = 8
LEARNING_RATE = 0.035

FEATURE_NAMES = [
    "return_1",
    "return_4",
    "return_16",
    "range_percent",
    "body_percent",
    "volume_ratio",
    "realized_volatility",
    "oi_change_1",
    "oi_change_4",
    "oi_value_change_4",
    "log_taker_ratio",
    "taker_ratio_change",
    "log_top_account_ratio",
    "log_top_position_ratio",
    "log_global_account_ratio",
    "funding_rate",
    "funding_change",
    "price_oi_interaction",
]


@dataclass(frozen=True)
class PriceRow:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class DerivativesRow:
    timestamp: datetime
    open_interest: float
    open_interest_value: float
    top_account_ratio: float
    top_position_ratio: float
    global_account_ratio: float
    taker_ratio: float
    funding_rate: float


@dataclass
class Sample:
    timestamp: datetime
    next_open: float
    future_close: dict[int, float]
    features: list[float]


@dataclass
class Trade:
    section: str
    side: str
    entry_time_utc: str
    exit_time_utc: str
    entry_price: float
    exit_price: float
    probability_up: float
    horizon_bars: int
    gross_pnl: float
    fees: float
    net_pnl: float


def safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0

    return number if math.isfinite(number) else 0.0


def parse_datetime(value: Any) -> datetime:
    raw = str(value).strip()

    if raw.replace(".", "", 1).isdigit():
        number = float(raw)

        if number > 10_000_000_000_000:
            number /= 1_000_000
        elif number > 10_000_000_000:
            number /= 1_000

        return datetime.fromtimestamp(
            number,
            tz=timezone.utc,
        )

    parsed = datetime.fromisoformat(
        raw.replace("Z", "+00:00")
    )

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)

    return parsed.astimezone(timezone.utc)


def load_prices() -> list[PriceRow]:
    if not PRICE_FILE.exists():
        raise FileNotFoundError(
            f"Price file not found: {PRICE_FILE}"
        )

    rows: list[PriceRow] = []

    with PRICE_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        for raw in reader:
            try:
                timestamp = parse_datetime(
                    raw.get("open_time_utc")
                    or raw.get("open_time")
                    or raw.get("timestamp")
                )
            except (TypeError, ValueError):
                continue

            row = PriceRow(
                timestamp=timestamp,
                open=safe_float(raw.get("open")),
                high=safe_float(raw.get("high")),
                low=safe_float(raw.get("low")),
                close=safe_float(raw.get("close")),
                volume=safe_float(raw.get("volume")),
            )

            if (
                row.open > 0
                and row.high > 0
                and row.low > 0
                and row.close > 0
            ):
                rows.append(row)

    rows.sort(key=lambda row: row.timestamp)

    return rows


def load_derivatives() -> dict[datetime, DerivativesRow]:
    if not DERIVATIVES_FILE.exists():
        raise FileNotFoundError(
            f"Derivatives file not found: {DERIVATIVES_FILE}"
        )

    output: dict[datetime, DerivativesRow] = {}

    with DERIVATIVES_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        for raw in reader:
            try:
                timestamp = parse_datetime(
                    raw.get("timestamp_utc")
                )
            except (TypeError, ValueError):
                continue

            output[timestamp] = DerivativesRow(
                timestamp=timestamp,
                open_interest=safe_float(
                    raw.get("open_interest")
                ),
                open_interest_value=safe_float(
                    raw.get("open_interest_value")
                ),
                top_account_ratio=safe_float(
                    raw.get("top_account_ratio")
                ),
                top_position_ratio=safe_float(
                    raw.get("top_position_ratio")
                ),
                global_account_ratio=safe_float(
                    raw.get("global_account_ratio")
                ),
                taker_ratio=safe_float(
                    raw.get("taker_buy_sell_ratio")
                ),
                funding_rate=safe_float(
                    raw.get("funding_rate")
                ),
            )

    return output


def percent_change(
    current: float,
    previous: float,
) -> float:
    if previous == 0:
        return 0.0

    return current / previous - 1.0


def safe_log_ratio(value: float) -> float:
    return math.log(max(value, 1e-9))


def build_samples(
    prices: list[PriceRow],
    derivatives: dict[datetime, DerivativesRow],
    horizons: set[int],
) -> list[Sample]:
    merged: list[
        tuple[PriceRow, DerivativesRow]
    ] = []

    for price in prices:
        derivative = derivatives.get(price.timestamp)

        if derivative is not None:
            merged.append((price, derivative))

    max_horizon = max(horizons)
    samples: list[Sample] = []

    for index in range(
        20,
        len(merged) - max_horizon - 1,
    ):
        price, derivative = merged[index]

        previous_price = merged[index - 1][0]
        price_4 = merged[index - 4][0]
        price_16 = merged[index - 16][0]

        previous_derivative = merged[index - 1][1]
        derivative_4 = merged[index - 4][1]

        recent_returns = [
            percent_change(
                merged[position][0].close,
                merged[position - 1][0].close,
            )
            for position in range(index - 15, index + 1)
        ]

        volume_average = statistics.fmean(
            merged[position][0].volume
            for position in range(index - 19, index + 1)
        )

        realized_volatility = (
            statistics.pstdev(recent_returns)
            if len(recent_returns) > 1
            else 0.0
        )

        return_1 = percent_change(
            price.close,
            previous_price.close,
        )

        oi_change_4 = percent_change(
            derivative.open_interest,
            derivative_4.open_interest,
        )

        features = [
            return_1,
            percent_change(
                price.close,
                price_4.close,
            ),
            percent_change(
                price.close,
                price_16.close,
            ),
            (
                price.high - price.low
            ) / price.close,
            (
                price.close - price.open
            ) / price.open,
            (
                price.volume / volume_average
                if volume_average > 0
                else 1.0
            ),
            realized_volatility,
            percent_change(
                derivative.open_interest,
                previous_derivative.open_interest,
            ),
            oi_change_4,
            percent_change(
                derivative.open_interest_value,
                derivative_4.open_interest_value,
            ),
            safe_log_ratio(
                derivative.taker_ratio
            ),
            safe_log_ratio(
                derivative.taker_ratio
            )
            - safe_log_ratio(
                previous_derivative.taker_ratio
            ),
            safe_log_ratio(
                derivative.top_account_ratio
            ),
            safe_log_ratio(
                derivative.top_position_ratio
            ),
            safe_log_ratio(
                derivative.global_account_ratio
            ),
            derivative.funding_rate,
            derivative.funding_rate
            - previous_derivative.funding_rate,
            return_1 * oi_change_4,
        ]

        if not all(
            math.isfinite(value)
            for value in features
        ):
            continue

        future_close = {
            horizon: merged[index + horizon][0].close
            for horizon in horizons
        }

        samples.append(
            Sample(
                timestamp=price.timestamp,
                next_open=merged[index + 1][0].open,
                future_close=future_close,
                features=features,
            )
        )

    return samples


def sigmoid(value: float) -> float:
    clipped = max(-35.0, min(35.0, value))
    return 1.0 / (1.0 + math.exp(-clipped))


def scaler(
    samples: list[Sample],
) -> tuple[list[float], list[float]]:
    means = [
        statistics.fmean(
            sample.features[index]
            for sample in samples
        )
        for index in range(len(FEATURE_NAMES))
    ]

    deviations = []

    for index, mean in enumerate(means):
        variance = statistics.fmean(
            (
                sample.features[index] - mean
            ) ** 2
            for sample in samples
        )

        deviations.append(
            math.sqrt(variance)
            if variance > 1e-18
            else 1.0
        )

    return means, deviations


def transform(
    features: list[float],
    means: list[float],
    deviations: list[float],
) -> list[float]:
    return [
        (value - mean) / deviation
        for value, mean, deviation in zip(
            features,
            means,
            deviations,
        )
    ]


def build_labels(
    samples: list[Sample],
    horizon: int,
) -> list[int]:
    labels = []

    for sample in samples:
        future_return = percent_change(
            sample.future_close[horizon],
            sample.next_open,
        )

        labels.append(
            1 if future_return > 0 else 0
        )

    return labels


def train_logistic(
    samples: list[Sample],
    labels: list[int],
    l2: float,
    seed: int,
) -> tuple[
    list[float],
    float,
    list[float],
    list[float],
]:
    means, deviations = scaler(samples)

    weights = [0.0] * len(FEATURE_NAMES)
    bias = 0.0

    order = list(range(len(samples)))
    random.Random(seed).shuffle(order)

    for epoch in range(EPOCHS):
        learning_rate = (
            LEARNING_RATE
            / (1.0 + epoch * 0.20)
        )

        random.Random(seed + epoch).shuffle(order)

        for position in order:
            features = transform(
                samples[position].features,
                means,
                deviations,
            )
            label = labels[position]

            linear = bias + sum(
                weight * feature
                for weight, feature in zip(
                    weights,
                    features,
                )
            )
            probability = sigmoid(linear)
            error = probability - label

            bias -= learning_rate * error

            for index in range(len(weights)):
                gradient = (
                    error * features[index]
                    + l2 * weights[index]
                )
                weights[index] -= (
                    learning_rate * gradient
                )

    return weights, bias, means, deviations


def probability(
    sample: Sample,
    model: tuple[
        list[float],
        float,
        list[float],
        list[float],
    ],
) -> float:
    weights, bias, means, deviations = model
    features = transform(
        sample.features,
        means,
        deviations,
    )

    return sigmoid(
        bias
        + sum(
            weight * feature
            for weight, feature in zip(
                weights,
                features,
            )
        )
    )


def run_backtest(
    section: str,
    samples: list[Sample],
    model: tuple[
        list[float],
        float,
        list[float],
        list[float],
    ],
    horizon: int,
    threshold: float,
    collect_trades: bool = False,
) -> dict[str, Any]:
    capital = INITIAL_CAPITAL
    peak = INITIAL_CAPITAL
    maximum_drawdown = 0.0
    trades: list[Trade] = []

    next_available_time: datetime | None = None

    for sample in samples:
        if (
            next_available_time is not None
            and sample.timestamp < next_available_time
        ):
            continue

        probability_up = probability(sample, model)

        if probability_up >= threshold:
            side = "LONG"
        elif probability_up <= 1.0 - threshold:
            side = "SHORT"
        else:
            continue

        entry = (
            sample.next_open
            * (
                1.0 + SLIPPAGE_RATE
                if side == "LONG"
                else 1.0 - SLIPPAGE_RATE
            )
        )

        raw_exit = sample.future_close[horizon]

        exit_price = (
            raw_exit
            * (
                1.0 - SLIPPAGE_RATE
                if side == "LONG"
                else 1.0 + SLIPPAGE_RATE
            )
        )

        position_value = (
            capital * POSITION_PERCENT / 100.0
        )
        quantity = position_value / entry

        if side == "LONG":
            gross_pnl = (
                exit_price - entry
            ) * quantity
        else:
            gross_pnl = (
                entry - exit_price
            ) * quantity

        fees = (
            entry * quantity * FEE_RATE_PER_SIDE
            + exit_price * quantity * FEE_RATE_PER_SIDE
        )

        net_pnl = gross_pnl - fees
        capital += net_pnl

        peak = max(peak, capital)
        drawdown = (
            (peak - capital) / peak
        ) * 100.0
        maximum_drawdown = max(
            maximum_drawdown,
            drawdown,
        )

        exit_time = (
            sample.timestamp
            + timedelta(minutes=15 * horizon)
        )

        trades.append(
            Trade(
                section=section,
                side=side,
                entry_time_utc=(
                    sample.timestamp
                    + timedelta(minutes=15)
                ).isoformat(),
                exit_time_utc=exit_time.isoformat(),
                entry_price=round(entry, 4),
                exit_price=round(exit_price, 4),
                probability_up=round(
                    probability_up,
                    6,
                ),
                horizon_bars=horizon,
                gross_pnl=round(gross_pnl, 4),
                fees=round(fees, 4),
                net_pnl=round(net_pnl, 4),
            )
        )

        next_available_time = exit_time

    winners = [
        trade
        for trade in trades
        if trade.net_pnl > 0
    ]
    losers = [
        trade
        for trade in trades
        if trade.net_pnl < 0
    ]

    gross_wins = sum(
        trade.net_pnl for trade in winners
    )
    gross_losses = abs(
        sum(
            trade.net_pnl for trade in losers
        )
    )

    profit_factor = (
        gross_wins / gross_losses
        if gross_losses > 0
        else None
    )

    result: dict[str, Any] = {
        "section": section,
        "final_capital": round(capital, 2),
        "return_percent": round(
            (
                capital / INITIAL_CAPITAL
                - 1.0
            ) * 100.0,
            4,
        ),
        "trades": len(trades),
        "win_rate_percent": round(
            (
                len(winners) / len(trades) * 100.0
            )
            if trades
            else 0.0,
            2,
        ),
        "profit_factor": (
            round(profit_factor, 4)
            if profit_factor is not None
            else None
        ),
        "max_drawdown_percent": round(
            maximum_drawdown,
            4,
        ),
        "fees": round(
            sum(trade.fees for trade in trades),
            2,
        ),
    }

    if collect_trades:
        result["trades_data"] = trades

    return result


def make_folds(
    samples: list[Sample],
) -> list[
    tuple[list[Sample], list[Sample]]
]:
    fold_size = len(samples) // (
        WALK_FORWARD_FOLDS + 1
    )
    folds = []

    for fold in range(WALK_FORWARD_FOLDS):
        train_end = fold_size * (fold + 1)
        validation_end = train_end + fold_size

        training = samples[:train_end]
        validation = samples[
            train_end:validation_end
        ]

        if len(training) >= 2000 and len(validation) >= 500:
            folds.append((training, validation))

    return folds


def robust_score(
    results: list[dict[str, Any]],
) -> tuple[bool, float, dict[str, Any]]:
    returns = [
        result["return_percent"]
        for result in results
    ]
    profit_factors = [
        (
            result["profit_factor"]
            if result["profit_factor"] is not None
            else 0.0
        )
        for result in results
    ]
    trades = sum(
        result["trades"]
        for result in results
    )
    profitable_folds = sum(
        1 for value in returns if value > 0
    )

    median_return = statistics.median(returns)
    median_pf = statistics.median(profit_factors)
    worst_return = min(returns)
    worst_drawdown = max(
        result["max_drawdown_percent"]
        for result in results
    )

    eligible = (
        trades >= 40
        and profitable_folds >= 3
        and median_return > 0
        and median_pf >= 1.0
        and worst_drawdown <= 12.0
    )

    score = (
        median_return
        + worst_return * 0.30
        + (median_pf - 1.0) * 5.0
        + profitable_folds * 0.20
        - worst_drawdown * 0.25
        - trades * 0.001
    )

    if not eligible:
        score -= 1000.0

    summary = {
        "eligible": eligible,
        "total_trades": trades,
        "profitable_folds": profitable_folds,
        "median_return": round(
            median_return,
            4,
        ),
        "median_profit_factor": round(
            median_pf,
            4,
        ),
        "worst_return": round(
            worst_return,
            4,
        ),
        "worst_drawdown": round(
            worst_drawdown,
            4,
        ),
        "score": round(score, 6),
    }

    return eligible, score, summary


def save_candidates(
    rows: list[dict[str, Any]],
) -> None:
    REPORTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    with CANDIDATES_FILE.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def save_trades(trades: list[Trade]) -> None:
    REPORTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = (
        list(asdict(trades[0]).keys())
        if trades
        else list(Trade.__dataclass_fields__.keys())
    )

    with FINAL_TRADES_FILE.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()

        for trade in trades:
            writer.writerow(asdict(trade))


def main() -> None:
    prices = load_prices()
    derivatives = load_derivatives()

    horizons = {4, 8}
    samples = build_samples(
        prices,
        derivatives,
        horizons,
    )

    if len(samples) < 20_000:
        raise ValueError(
            f"Only {len(samples)} merged samples are available"
        )

    final_start_time = (
        samples[-1].timestamp
        - timedelta(days=FINAL_HOLDOUT_DAYS)
    )

    final_start_index = next(
        index
        for index, sample in enumerate(samples)
        if sample.timestamp >= final_start_time
    )

    development_samples = samples[:final_start_index]
    final_samples = samples[final_start_index:]

    folds = make_folds(development_samples)

    if len(folds) < 4:
        raise ValueError(
            "Not enough walk-forward folds"
        )

    candidates = [
        (horizon, l2, threshold)
        for horizon in (4, 8)
        for l2 in (0.0001, 0.001, 0.01)
        for threshold in (
            0.55,
            0.60,
            0.65,
        )
    ]

    print("\nPHASE 6 DERIVATIVES ML LAB")
    print("=" * 74)
    print(f"Merged samples: {len(samples)}")
    print(f"Development samples: {len(development_samples)}")
    print(f"Final 90-day samples: {len(final_samples)}")
    print(f"Walk-forward folds: {len(folds)}")
    print(f"Candidates: {len(candidates)}")
    print(
        "Features: price, volume, open interest, "
        "taker flow, trader positioning, funding"
    )

    candidate_rows: list[dict[str, Any]] = []
    best: tuple[int, float, float] | None = None
    best_score = -math.inf
    best_fold_results: list[dict[str, Any]] | None = None

    model_cache: dict[
        tuple[int, float, int],
        tuple[
            list[float],
            float,
            list[float],
            list[float],
        ],
    ] = {}

    for candidate_number, (
        horizon,
        l2,
        threshold,
    ) in enumerate(candidates, start=1):
        fold_results = []

        for fold_number, (
            training,
            validation,
        ) in enumerate(folds, start=1):
            cache_key = (
                horizon,
                l2,
                fold_number,
            )

            model = model_cache.get(cache_key)

            if model is None:
                labels = build_labels(
                    training,
                    horizon,
                )
                model = train_logistic(
                    training,
                    labels,
                    l2,
                    seed=1000 + fold_number,
                )
                model_cache[cache_key] = model

            fold_results.append(
                run_backtest(
                    f"FOLD_{fold_number}",
                    validation,
                    model,
                    horizon,
                    threshold,
                )
            )

        eligible, score, summary = robust_score(
            fold_results
        )

        row = {
            "horizon_bars": horizon,
            "l2": l2,
            "threshold": threshold,
            **summary,
            "fold_returns": json.dumps(
                [
                    result["return_percent"]
                    for result in fold_results
                ]
            ),
            "fold_profit_factors": json.dumps(
                [
                    result["profit_factor"]
                    for result in fold_results
                ]
            ),
        }

        candidate_rows.append(row)

        if eligible and score > best_score:
            best = (horizon, l2, threshold)
            best_score = score
            best_fold_results = fold_results

        print(
            f"Checked {candidate_number}/{len(candidates)} "
            f"(h={horizon}, l2={l2}, t={threshold})"
        )

    save_candidates(candidate_rows)

    eligible_rows = [
        row
        for row in candidate_rows
        if row["eligible"]
    ]
    eligible_rows.sort(
        key=lambda row: row["score"],
        reverse=True,
    )

    print(
        "\nRobust ML candidates: "
        f"{len(eligible_rows)}/{len(candidate_rows)}"
    )

    if eligible_rows:
        print("\nTOP ROBUST ML CANDIDATES")
        print("-" * 74)

        for rank, row in enumerate(
            eligible_rows[:10],
            start=1,
        ):
            print(
                f"#{rank} horizon={row['horizon_bars']} "
                f"threshold={row['threshold']} "
                f"l2={row['l2']} | "
                f"median={row['median_return']:.3f}% "
                f"PF={row['median_profit_factor']:.3f} "
                f"folds={row['profitable_folds']}/5 "
                f"trades={row['total_trades']}"
            )

    REPORTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    if best is None or best_fold_results is None:
        summary = {
            "features": FEATURE_NAMES,
            "candidate_count": len(candidates),
            "robust_candidate_count": 0,
            "final_holdout_opened": False,
            "verdict": "NO_ROBUST_DERIVATIVES_MODEL",
            "important_note": (
                "No model passed the walk-forward development "
                "rules, so the final 90-day holdout stayed untouched."
            ),
        }

        with SUMMARY_FILE.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                summary,
                file,
                indent=4,
            )

        print("\nVERDICT")
        print("-" * 74)
        print("NO_ROBUST_DERIVATIVES_MODEL")
        print(
            "The final 90-day holdout remains untouched."
        )
        print(f"\nCandidates: {CANDIDATES_FILE}")
        print(f"Summary: {SUMMARY_FILE}")
        return

    horizon, l2, threshold = best

    final_labels = build_labels(
        development_samples,
        horizon,
    )

    final_model = train_logistic(
        development_samples,
        final_labels,
        l2,
        seed=2026,
    )

    final_result = run_backtest(
        "FINAL_90_DAYS",
        final_samples,
        final_model,
        horizon,
        threshold,
        collect_trades=True,
    )

    final_trades = final_result.pop(
        "trades_data",
        [],
    )
    save_trades(final_trades)

    final_pf = (
        final_result["profit_factor"]
        if final_result["profit_factor"] is not None
        else 0.0
    )

    passed = (
        final_result["return_percent"] > 0
        and final_pf >= 1.10
        and final_result["trades"] >= 10
        and final_result["max_drawdown_percent"] <= 10.0
    )

    verdict = (
        "PAPER_TEST_CANDIDATE"
        if passed
        else "RESEARCH_ONLY"
    )

    weights, bias, means, deviations = final_model

    feature_weights = sorted(
        [
            {
                "feature": name,
                "weight": round(weight, 6),
            }
            for name, weight in zip(
                FEATURE_NAMES,
                weights,
            )
        ],
        key=lambda item: abs(item["weight"]),
        reverse=True,
    )

    summary = {
        "features": FEATURE_NAMES,
        "candidate_count": len(candidates),
        "robust_candidate_count": len(
            eligible_rows
        ),
        "selected": {
            "horizon_bars": horizon,
            "l2": l2,
            "threshold": threshold,
            "development_score": round(
                best_score,
                6,
            ),
        },
        "walk_forward_results": best_fold_results,
        "final_result": final_result,
        "feature_weights": feature_weights,
        "model_bias": round(bias, 6),
        "verdict": verdict,
        "important_note": (
            "The final 90-day period was not used to choose "
            "the model or probability threshold."
        ),
    }

    with SUMMARY_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\nSELECTED MODEL")
    print("-" * 74)
    print(f"Horizon bars: {horizon}")
    print(f"L2: {l2}")
    print(f"Threshold: {threshold}")

    print("\nFINAL 90-DAY HOLDOUT")
    print("-" * 74)
    print(json.dumps(final_result, indent=4))

    print("\nMOST INFLUENTIAL FEATURES")
    print("-" * 74)

    for item in feature_weights[:10]:
        print(
            f"{item['feature']:<30}"
            f"{item['weight']:>12.6f}"
        )

    print("\nVERDICT")
    print("-" * 74)
    print(verdict)

    print(f"\nCandidates: {CANDIDATES_FILE}")
    print(f"Summary: {SUMMARY_FILE}")
    print(f"Final trades: {FINAL_TRADES_FILE}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Derivatives ML lab error: {error}")
        raise
