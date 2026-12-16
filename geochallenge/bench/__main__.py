"""``python -m geochallenge.bench build|check|run|score`` (see the package docstring)."""
import argparse
import sys


def _build(args):
    from . import build
    builder = build.BUILDERS[args.set]
    problems = builder(root=args.root, n=args.n or build.DEFAULT_N[args.set], seed=args.seed,
                       max_mb=args.max_mb, force=args.force, keep_raw=args.keep_raw)
    return 1 if problems else 0


def _check(args):
    from . import build
    return 1 if build.check_set(args.set, root=args.root) else 0


def _run(args):
    from . import run
    return run.run_bench(args.set, args.name, root=args.root, limit=args.limit, only=args.only,
                         agent_args=args.agent_args, max_seconds=args.max_seconds,
                         max_steps=args.max_steps, llm=args.llm, model=args.model,
                         outer_timeout=args.outer_timeout, dry_run=args.dry_run,
                         ignore_quota=args.ignore_quota, quota_hours=args.quota_hours)


def _score(args):
    from . import score
    score.score_run(args.set, args.name, root=args.root, baseline=args.baseline,
                    countries=not args.no_country)
    return 0


def build_parser():
    from . import build, run
    parser = argparse.ArgumentParser(
        prog="python -m geochallenge.bench",
        description="Benchmark harness: build frozen query sets, run the agent, score runs.")
    parser.add_argument("--root", help="repository holding runs/ and .cache/ (default: "
                                       "GEOCHAL_BENCH_ROOT, else this checkout)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="download and freeze a query set (osv5m, frengor)")
    p.add_argument("set", choices=sorted(build.BUILDERS))
    p.add_argument("--n", type=int, help="images (default: osv5m 40, frengor 20)")
    p.add_argument("--seed", type=int, default=build.SEED)
    p.add_argument("--max-mb", type=float, default=build.MAX_MB, help="download limit")
    p.add_argument("--force", action="store_true", help="rebuild a frozen set")
    p.add_argument("--keep-raw", action="store_true", help="keep the raw downloads")
    p.set_defaults(func=_build)

    p = sub.add_parser("check", help="leak check of a built set against its answers "
                                     "(examiner side; prints counts only)")
    p.add_argument("set")
    p.set_defaults(func=_check)

    p = sub.add_parser("run", help="run the agent on a set, one image at a time (resumable)")
    p.add_argument("--set", required=True, help="dev or a built set")
    p.add_argument("--name", required=True, help="run name: runs/benchrun/NAME")
    p.add_argument("--limit", type=int, help="first N images of the set (after --only)")
    p.add_argument("--only", help="comma-separated ids, e.g. s03,s07")
    p.add_argument("--agent-args", default="", help="extra agent arguments, one string")
    p.add_argument("--max-seconds", type=float, default=run.MAX_SECONDS)
    p.add_argument("--max-steps", type=int, default=run.MAX_STEPS,
                   help="agent steps; the prelude tools count as steps")
    p.add_argument("--llm", help="agent brain (opencode when absent)")
    p.add_argument("--model", help="agent brain model")
    p.add_argument("--outer-timeout", type=float,
                   help="seconds before the agent is killed (default max-seconds + 300)")
    p.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    p.add_argument("--ignore-quota", action="store_true",
                   help="start an opencode brain despite a fresh quota error")
    p.add_argument("--quota-hours", type=float, default=run.QUOTA_HOURS,
                   help="an OpenCode quota error is fresh for this many hours")
    p.set_defaults(func=_run)

    p = sub.add_parser("score", help="score a run against the set's answers (examiner side)")
    p.add_argument("--set", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--baseline", help="another run of the same set: paired comparison")
    p.add_argument("--no-country", action="store_true",
                   help="skip the country lookups (no network)")
    p.set_defaults(func=_score)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
