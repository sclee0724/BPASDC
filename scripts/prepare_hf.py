"""Prepare the model upload folder and link the companion repositories."""

import argparse
import json
from pathlib import Path
import re

from model_io import ROOT, read_manifest, restore_archive, verify


def repository_id(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise argparse.ArgumentTypeError("Use OWNER/REPOSITORY")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-zip", type=Path)
    parser.add_argument("--training-zip", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "hf_ready")
    parser.add_argument("--repo-id", type=repository_id, help="Hugging Face model repository")
    parser.add_argument("--github-repo", type=repository_id, help="Companion GitHub repository")
    args = parser.parse_args()
    if bool(args.weights_zip) != bool(args.training_zip):
        parser.error("Pass both ZIP paths, or point --output at the prepared model folder")
    if bool(args.repo_id) != bool(args.github_repo):
        parser.error("Pass --repo-id and --github-repo together")
    output = args.output.expanduser().resolve()
    manifest = read_manifest()
    if args.weights_zip:
        restore_archive(args.weights_zip, output, manifest, "selected")
        restore_archive(args.training_zip, output, manifest, "initialization")
    count = verify(output, manifest)

    if args.repo_id:
        previous = manifest.get("repo_id", "HF_OWNER/BPASDC")
        for name in ("README.md", "README_KO.md"):
            path = ROOT / name
            if path.is_file():
                contents = path.read_text(encoding="utf-8")
                updated = contents.replace(f"https://huggingface.co/{previous}/tree/main",
                                           f"https://huggingface.co/{args.repo_id}/tree/main")
                path.write_text(updated, encoding="utf-8")
        manifest.update(repo_id=args.repo_id, github_repo=args.github_repo)
        (ROOT / "models/model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    card = (ROOT / "models/MODEL_CARD.md").read_text(encoding="utf-8")
    if github_repo := manifest.get("github_repo"):
        link = f"[Code and figures on GitHub](https://github.com/{github_repo})"
        card = card.replace("# BPASDC\n", f"# BPASDC\n\n{link}\n", 1)
    (output / "README.md").write_text(card, encoding="utf-8")
    (output / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {count} verified artifacts in {output}")
    if args.repo_id:
        print(f"Hugging Face: https://huggingface.co/{args.repo_id}")
        print(f"GitHub: https://github.com/{args.github_repo}")


if __name__ == "__main__":
    main()
