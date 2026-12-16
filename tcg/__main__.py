import argparse
import json
from pathlib import Path

from .data import audit, template
from .experiment import evaluate, predict, train

REAL = Path("data/real")
RUN = Path("runs/real/run-001")


def main():
    parser = argparse.ArgumentParser(description="Identifikasi cetakan Pokémon dan Yu-Gi-Oh!")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("manifest").add_argument("--data", type=Path, default=REAL)
    audit_cmd = commands.add_parser("audit")
    audit_cmd.add_argument("--manifest", type=Path, default=REAL/"manifest.csv")
    audit_cmd.add_argument("--source", type=Path, help="Default: source.json di sebelah manifest")
    audit_cmd.add_argument("--run", type=Path, default=RUN)
    for cmd in ("train", "evaluate", "predict"):
        sub = commands.add_parser(cmd)
        sub.add_argument("--run", type=Path, default=RUN)
        if cmd == "predict":
            sub.add_argument("image", type=Path)
            sub.add_argument("--method", choices=["baseline", "ga"], default="ga")
    commands.add_parser("smoke").add_argument("--root", type=Path, default=Path("runs/smoke"))
    args = parser.parse_args()
    try:
        if args.command == "manifest":
            template(args.data)
        elif args.command == "audit":
            audit(args.manifest, args.source or args.manifest.parent/"source.json", args.run)
        elif args.command == "train":
            train(args.run)
        elif args.command == "evaluate":
            evaluate(args.run)
        elif args.command == "predict":
            print(json.dumps(predict(args.run, args.image, args.method), indent=2, ensure_ascii=False))
        else:
            from .smoke import smoke
            smoke(args.root)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Gagal: {exc}\n")


if __name__ == "__main__":
    main()
