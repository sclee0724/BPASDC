"""Download selected artifacts from Hugging Face or restore the collected local ZIP."""

import argparse
from pathlib import Path

from model_io import ROOT, read_manifest, restore_archive, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--repo-id", help="Override the Hugging Face repository configured in the model manifest")
    sources.add_argument("--weights-zip", type=Path, help="Original BPASDC_hf_weights.zip")
    parser.add_argument("--training-zip", type=Path, help="BPASDC_training_dependencies.zip, used with --weights-zip")
    parser.add_argument("--revision", default="main", help="Use a model commit ID to pin a published snapshot")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/pretrained")
    args = parser.parse_args()
    args.output = args.output.expanduser().resolve()
    manifest = read_manifest()
    if args.weights_zip:
        if args.training_zip is None:
            parser.error("Local restoration requires --weights-zip and --training-zip")
        restore_archive(args.weights_zip, args.output, manifest, "selected")
        restore_archive(args.training_zip, args.output, manifest, "initialization")
        count = verify(args.output, manifest)
    else:
        if args.training_zip is not None:
            parser.error("Use --training-zip with --weights-zip")
        repo_id = args.repo_id or manifest.get("repo_id")
        if not repo_id:
            parser.error("Pass --repo-id OWNER/BPASDC or configure the public repository with prepare_hf.py")
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id, revision=args.revision, local_dir=args.output,
                          allow_patterns=[row["path"] for row in manifest["files"]] + ["model_manifest.json"])
        count = verify(args.output, manifest)
    print(f"Verified {count} artifacts in {args.output.resolve()}")


if __name__ == "__main__":
    main()
