"""Command-line interface for model runs and local table reconstruction."""

import argparse

from .models import registry


def main():
    parser = argparse.ArgumentParser(prog="python -m rank1", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd, help_text in [
        ("rank", "Rank and intervene on adapter components"),
        ("audit", "Measure hit rates and leakage"),
        ("alignment", "Compare singular vectors to activation differences"),
        ("overlap", "Test reuse of independently trained rank-one directions"),
        ("directions", "Fit base-model directions for six tasks"),
        ("ablate", "Remove trigger directions and control directions"),
    ]:
        p = sub.add_parser(cmd, help=help_text)
        if cmd != "directions":
            p.add_argument("name", choices=registry(), metavar="TASK_rRANK")
        p.add_argument("--gpu", type=int, default=0)
        if cmd == "rank":
            p.add_argument(
                "--methods",
                nargs="+",
                choices=["deltamask", "ig", "svd", "random0", "random1"],
                default=["deltamask"],
            )
            p.add_argument("--k", type=int, nargs="+", choices=(1, 2, 4, 8, 16, 32), default=[1])
            p.add_argument("--protocol", choices=["disjoint", "original"], default="disjoint")
    p = sub.add_parser("tables", help="Rebuild tables without model downloads")
    p.add_argument("--runs", help="Directory with fresh runs instead of the bundled reference")
    p.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.command == "tables":
        from .tables import tables

        return tables(args.runs, args.plot)
    if args.command in ("directions", "ablate"):
        from . import directions

        return (directions.fit_directions if args.command == "directions" else directions.ablate)(args)
    from . import runner

    return getattr(runner, args.command)(args, registry()[args.name])


if __name__ == "__main__":
    main()
