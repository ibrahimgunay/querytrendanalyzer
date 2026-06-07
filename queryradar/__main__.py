"""queryradar CLI:  python -m queryradar {demo,sample,analyze,serve,test}"""
from __future__ import annotations

import argparse
import importlib
import sys

from .llm import make_client
from .pipeline import analyze
from .export import write_all


def _print(report):
    m = report.metrics
    print(f"\nsummary: {report.summary}\n")
    if m.psi is not None:
        print(f"drift: PSI={m.psi} ({m.psi_label}) · JSD={m.jsd} ({m.jsd_label}) · severity={m.severity}")
    print(f"queries={report.n_queries} clusters={report.n_clusters} alerts={report.n_alerts}\n")
    for a in report.alerts:
        print(f"  [{a.severity:6}] {a.status.value:10} — {a.label}")


def _cfg(args):
    from .config import Config
    c = Config()
    if getattr(args, "autorate", False):
        c.autorate.enabled = True
    return c


def cmd_demo(args):
    from .datagen import make_query_dataset
    base, cur, truth = make_query_dataset(n_per_topic=60)
    print(f"[demo] baseline={len(base)} current={len(cur)} | planted truth: {truth}")
    report = analyze(base, cur, make_client("stub"), config=_cfg(args))
    _print(report)
    paths = write_all(report, out_dir=args.out)
    print(f"wrote: {', '.join(paths)}\nopen {args.out}/report.html")


def cmd_sample(args):
    from .sample_data import generate
    from .loader import load_csv
    b, c = generate(output_dir=args.data)
    base, cur = load_csv(b, window="baseline"), load_csv(c, window="current")
    report = analyze(base, cur, make_client("stub"), config=_cfg(args))
    _print(report)
    paths = write_all(report, out_dir=args.out)
    print(f"wrote: {', '.join(paths)}\nopen {args.out}/report.html")


def cmd_analyze(args):
    from .loader import load_csv
    base = load_csv(args.baseline, window="baseline") if args.baseline else []
    cur = load_csv(args.current, window="current")
    report = analyze(base, cur, make_client(args.provider, args.model), config=_cfg(args))
    _print(report)
    paths = write_all(report, out_dir=args.out)
    print(f"wrote: {', '.join(paths)}")


def cmd_serve(args):
    import http.server, os, webbrowser
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    print(f"serving http://localhost:{args.port}/report.html (Ctrl-C to stop)")
    webbrowser.open(f"http://localhost:{args.port}/report.html")
    os.chdir(out)
    http.server.HTTPServer(("", args.port), http.server.SimpleHTTPRequestHandler).serve_forever()


def cmd_test(args):
    rc = 0
    for mod in ["demo.test_core", "demo.test_pipeline", "demo.test_autorater"]:
        try:
            importlib.import_module(mod).main()
        except SystemExit as e:
            rc = rc or int(e.code or 0)
    sys.exit(rc)


def main():
    ap = argparse.ArgumentParser(prog="queryradar")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo"); d.set_defaults(func=cmd_demo); d.add_argument("--out", default="./qr_out")
    d.add_argument("--autorate", action="store_true", help="run per-result helpfulness+completion autoraters")
    s = sub.add_parser("sample"); s.set_defaults(func=cmd_sample)
    s.add_argument("--data", default="sample_data"); s.add_argument("--out", default="./reports")
    s.add_argument("--autorate", action="store_true", help="run per-result helpfulness+completion autoraters")
    a = sub.add_parser("analyze"); a.set_defaults(func=cmd_analyze)
    a.add_argument("--baseline", default=None); a.add_argument("--current", required=True)
    a.add_argument("--provider", default="stub", choices=["stub","openai","gemini"])
    a.add_argument("--model", default=None); a.add_argument("--out", default="./reports")
    a.add_argument("--autorate", action="store_true", help="run per-result helpfulness+completion autoraters")
    sv = sub.add_parser("serve"); sv.set_defaults(func=cmd_serve)
    sv.add_argument("--out", default="./reports"); sv.add_argument("--port", default=8765, type=int)
    t = sub.add_parser("test"); t.set_defaults(func=cmd_test)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
