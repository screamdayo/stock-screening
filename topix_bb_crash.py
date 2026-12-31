"""TOPIX BB crash sensor. Daily simulation only. No broker connection."""
import json
from pathlib import Path

import pandas as pd


def breadth(prices, codes, days):
    stocks = prices.loc[prices.Code.isin(codes), ["Date", "Code", "C"]].copy()
    stocks["Date"] = pd.to_datetime(stocks.Date)
    close = stocks.pivot(index="Date", columns="Code", values="C").reindex(days)
    window = close.where(close > 0).rolling(20)
    mean = window.mean()
    sigma = window.std(ddof=0)
    count = mean.count(axis=1)
    below = ((mean - close > 3 * sigma) & (sigma > 0)).sum(axis=1)
    return pd.DataFrame({"n": count, "below": below})


def evaluate(ix, counts, previous=None):
    """Resume from the last saved trading day, replay missed sessions silently."""
    if not ix.index.is_unique or not ix.index.is_monotonic_increasing:
        raise ValueError("TOPIX日付の重複または逆転")
    if len(ix) < 80 or not (ix[["O", "L", "C"]] > 0).all().all():
        raise ValueError("TOPIX日足不足")
    days = ix.index.strftime("%Y-%m-%d").tolist()
    prev = previous or {}
    if prev.get("date") == days[-1]:
        return prev, None
    if prev.get("date", "") > days[-1]:
        raise ValueError("TOPIX日付が前回より古い")
    resume = prev.get("date") in days[19:]
    start = days.index(prev["date"]) + 1 if resume else 19
    state = dict(prev.get("state", {})) if resume else {}
    band = ix.C.rolling(20)
    upper = band.mean() + 2 * band.std(ddof=0)
    reversal = (ix.C > ix.O) & (ix.C > ix.C.shift()) & (ix.L > ix.L.shift())
    for i in range(start, len(days)):
        date = days[i]
        row = ix.iloc[i]
        n, below = int(counts.n.iloc[i]), int(counts.below.iloc[i])
        if n <= 0:
            raise ValueError(f"{date} 判定対象なし")
        pct = 100 * below / n
        events = []
        if state.pop("exit_next", False):
            events.append(f"仮想決済 寄付 {row.O:.2f}（{row.O/state['entry']-1:+.2%}）")
            for key in ("entry", "buy", "age", "warn5", "warn7"):
                state.pop(key, None)
        if state.pop("buy_next", False):
            state.update(entry=float(row.O), buy=date, age=-1)
            events.append(f"仮想買い 寄付 {row.O:.2f}")
        if state.get("alert"):
            state["wait"] += 1
            if state["wait"] > 10:
                state.pop("alert")
                state.pop("wait")
                state.pop("confirmed", None)
        if below * 100 >= 4 * n and "alert" not in state:
            state.update(alert=date, wait=0)
            events.append("警戒開始（保有中は追加買いなし）" if "entry" in state
                          else "警戒開始。翌日から10営業日、反転待ち")
        if state.get("wait", 0) and not state.get("confirmed") and reversal.iloc[i]:
            state["confirmed"] = date
            if "entry" not in state:
                state["buy_next"] = True
                events.append("反転確認。翌営業日寄付で仮想買い")
        if "entry" in state:
            price = state["entry"]
            state["age"] += 1
            if row.L <= price * .93 and not state.get("warn7"):
                events.append("警告 日中安値が−7%以下（引け後確認）")
                state["warn7"] = True
            if row.C <= price * .95 and not state.get("warn5"):
                events.append("警告 終値が−5%以下")
                state["warn5"] = True
            if row.C >= upper.iloc[i] or state["age"] >= 49:
                reason = "終値＋2σ到達" if row.C >= upper.iloc[i] else "50営業日期限"
                events.append(f"{reason}。翌営業日寄付で仮想決済")
                state["exit_next"] = True

    result = dict(date=date, state=state, eligible=n, below=below, pct=pct,
                  close=float(row.C), upper=float(upper.iloc[i]), events=events)
    lines = [f"📉 **TOPIX 新暴落センサー {date}**（シミュレーション）",
             f"プライム −3σ割れ {below}/{n}（{pct:.2f}%）", *events,
             f"終値 {row.C:.2f} ／ ＋2σ {upper.iloc[i]:.2f}"]
    if "entry" in state:
        lines.append(f"{state['buy']} 寄付比 {row.C/state['entry']-1:+.2%} ／ "
                     f"{state['age']}営業日経過（上限50）")
    return result, "\n".join(lines) if events else None


def run(prices, codes, payload):
    import download
    import notifier
    from logger import get_logger

    logger = get_logger(__name__)
    key = "topix_bb_crash"
    path = Path("docs/pinch_sensor.json")
    try:
        previous = json.loads(path.read_text(encoding="utf-8")).get(key) if path.exists() else None
        if previous:
            payload[key] = previous
        days = pd.DatetimeIndex(prices.Date.unique()).sort_values()
        if previous and previous["date"] == days[-1].date().isoformat():
            return
        res = download._request_with_retry(
            f"{download.BASE_URL}/indices/bars/daily/topix",
            params={"from": str(days[0].date()), "to": str(days[-1].date())})
        res.raise_for_status()
        ix = pd.DataFrame(res.json()["data"])
        ix["Date"] = pd.to_datetime(ix.Date)
        ix = ix.set_index("Date").sort_index()[["O", "L", "C"]].astype(float)
        if not ix.index.equals(days):
            raise ValueError("TOPIXと株価の営業日不一致")
        counts = breadth(prices, codes, days)
        if counts.n.iloc[-1] < len(codes) * .90:
            raise ValueError("プライムの有効株価が90%未満")
        result, message = evaluate(ix, counts, previous)
        logger.info("TOPIX BB %s", result)
        if message:
            notifier._post(message)
        payload[key] = result
    except Exception:
        logger.exception("TOPIX新暴落センサーの更新失敗。既存センサーは継続")
