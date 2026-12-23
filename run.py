"""Regenerate Figures 2–5 from the synthetic example or controlled research inputs."""

import argparse
import importlib
import json
from pathlib import Path

import matplotlib as mpl
from gkrs.models import run_models
from gkrs.simulate import simulate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--study",
        type=Path,
        help="Path to the controlled input directory. Default: synthetic example.",
    )
    p.add_argument("--out", type=Path, help="New output directory. Required with --study.")
    p.add_argument(
        "--full", action="store_true", help="Add PDF, SVG and 600 dpi TIFF to PNG previews."
    )
    p.add_argument("--figures", nargs="+", choices=["2", "3", "4", "5"], default=list("2345"))
    args = p.parse_args()
    demo = args.study is None
    root = Path(__file__).resolve().parent
    dest = (args.out or root / "results" / "demo").resolve()
    if not demo and (not args.out or dest.is_relative_to(root)):
        p.error("Use an explicit --out outside the public repository for controlled inputs.")
    if dest.exists() and any(dest.iterdir()):
        p.error("Choose an empty output directory with --out to keep runs separate.")
    data = dest / "example_inputs" if demo else args.study.resolve()
    if demo:
        print("SYNTHETIC EXAMPLE. No study records or MRI scans.", flush=True)
        simulate(data)
    else:
        print("CONTROLLED DATA. Keep all outputs outside public version control.", flush=True)
    inputs = dest / "inputs"
    table_dir = dest / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    run_models(data, inputs, synthetic=demo)
    for n in dict.fromkeys(args.figures):
        with mpl.rc_context():
            mod = importlib.import_module("gkrs.figure" + n)
            mod.render(
                inputs, table_dir, dest / "figures", demo, args.full, *([data] if n == "4" else [])
            )
        print("Rendered Figure", n, flush=True)
    from gkrs.verify import verify

    if set(args.figures) == set("2345"):
        summary = verify(dest, demo)
        (dest / "verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Completed", dest)


if __name__ == "__main__":
    main()
