"""Downloads Binance spot bars (klines) into a CSV.

    python fetch.py SYMBOL INTERVAL START_MS END_MS OUT.csv

Bars whose open time is in [START_MS, END_MS), in milliseconds since 1970 UTC.
INTERVAL is one of 5m, 15m, 1h, 4h, 1d. This is public market data and needs no
key. Every field is parsed as a number before it is written, so the CSV holds
nothing but numbers. Needs only the standard library.
"""
import json
import sys
import time
import urllib.request

HOST = "https://data-api.binance.vision"
STEP_MS = {"5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000,
           "1d": 86_400_000}


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "curl"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=30) as reply:
                return json.loads(reply.read().decode("ascii"))
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2.0 * (attempt + 1))


def main():
    symbol, interval = sys.argv[1], sys.argv[2]
    start, end, out = int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    step = STEP_MS[interval]

    # A page holds at most 1,000 bars
    rows = {}
    cursor = start
    while cursor < end:
        page = get("%s/api/v3/klines?symbol=%s&interval=%s&startTime=%d&endTime=%d&limit=1000"
                   % (HOST, symbol, interval, cursor, end - 1))
        if not page:
            break
        for k in page:
            open_time = int(k[0])
            if start <= open_time < end:
                rows[open_time] = (float(k[1]), float(k[2]), float(k[3]), float(k[4]),
                                   float(k[5]), int(k[8]))
        cursor = int(page[-1][0]) + step
        time.sleep(0.2)
    if not rows:
        raise SystemExit("no bars for %s %s in that period" % (symbol, interval))

    times = sorted(rows)
    with open(out, "w", encoding="ascii", newline="\n") as f:
        f.write("open_time_ms,open,high,low,close,volume,trades\n")
        for t in times:
            o, h, l, c, v, n = rows[t]
            f.write("%d,%.8f,%.8f,%.8f,%.8f,%.8f,%d\n" % (t, o, h, l, c, v, n))

    # A gap is a stretch with no bars: the exchange was down
    gaps = sum(1 for a, b in zip(times, times[1:]) if b - a != step)
    print("%s %s: %d bars, %s to %s UTC, %d gaps"
          % (symbol, interval, len(times),
             time.strftime("%Y-%m-%d %H:%M", time.gmtime(times[0] / 1000)),
             time.strftime("%Y-%m-%d %H:%M", time.gmtime(times[-1] / 1000)), gaps))


if __name__ == "__main__":
    main()
