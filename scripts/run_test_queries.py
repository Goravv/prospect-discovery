"""Run the 5 assessment queries against a running API and save the real responses + timings.

    python -m scripts.run_test_queries                    # http://localhost:4000
    python -m scripts.run_test_queries https://your-app.onrender.com
"""
import json
import os
import re
import sys
import time

import httpx

QUERIES = [
    "Football lovers in Washington DC in USA",
    "Digital marketing agency owners in New York USA",
    "Startup founders in London UK",
    "Cricket lovers in Ahmedabad India",
    "Restaurant owners in Dubai UAE",
]


def main() -> None:
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:4000").rstrip("/")
    os.makedirs("samples", exist_ok=True)
    log = []
    with httpx.Client(timeout=90) as client:
        for q in QUERIES:
            t = time.perf_counter()
            r = client.post(f"{base}/prospect-discovery", json={"query": q})
            ms = int((time.perf_counter() - t) * 1000)
            body = r.json()
            slug = re.sub(r"[^a-z0-9]+", "_", q.lower()).strip("_")
            with open(f"samples/{slug}.json", "w", encoding="utf-8") as fh:
                json.dump(body, fh, indent=2, ensure_ascii=False)
            line = f"{q!r}: HTTP {r.status_code}, {body.get('total_prospects', 0)} prospects, {ms} ms"
            print(line)
            log.append(line)
    with open("samples/run_log.txt", "w", encoding="utf-8") as fh:
        fh.write(f"Run at {time.strftime('%Y-%m-%d %H:%M:%S')} against {base}\n" + "\n".join(log) + "\n")


if __name__ == "__main__":
    main()
