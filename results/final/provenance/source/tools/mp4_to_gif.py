"""Convert MP4 files to looping GIFs for presentations.

Examples (run from the repository root):
    python -m tools.mp4_to_gif clip.mp4
    python -m tools.mp4_to_gif clip.mp4 -o demo.gif --start 2 --duration 6
    python -m tools.mp4_to_gif results/videos --out-dir results/gifs --fps 10

Requires FFmpeg on PATH, or: python -m pip install imageio-ffmpeg
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than zero")
    return number


def nonnegative_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than or equal to zero")
    return number


def find_ffmpeg() -> str:
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError(
            "FFmpeg was not found. Install it on PATH or run: "
            "python -m pip install imageio-ffmpeg"
        ) from exc


def convert(source: Path, destination: Path, ffmpeg: str, args: argparse.Namespace) -> None:
    if destination.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {destination} (use --overwrite to replace it)")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Generate a palette for this clip and avoid enlarging small source videos.
    filters = (
        f"fps={args.fps},scale=w='min(iw,{args.width})':h=-1:flags=lanczos,"
        "split[video][palette_input];"
        "[palette_input]palettegen=stats_mode=diff[palette];"
        "[video][palette]paletteuse=dither=sierra2_4a[out]"
    )
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    if args.start:
        command += ["-ss", str(args.start)]
    command += ["-i", str(source)]
    if args.duration is not None:
        command += ["-t", str(args.duration)]
    command += ["-filter_complex", filters, "-map", "[out]", "-an", "-loop", "0"]

    # Finish encoding before touching the destination, including when overwriting.
    temporary = destination.parent / f".mp4_to_gif_{uuid4().hex}.gif"
    try:
        with temporary.open("xb"):
            pass
        result = subprocess.run(command + [str(temporary)], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or "FFmpeg conversion failed")
        if not temporary.exists() or temporary.stat().st_size == 0:
            raise RuntimeError("No frames were produced; check --start and --duration")
        if args.overwrite:
            temporary.replace(destination)
        else:
            with destination.open("xb") as output, temporary.open("rb") as encoded:
                shutil.copyfileobj(encoded, output)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=Path, help="MP4 files or folders (folders are not searched recursively)")
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("-o", "--output", type=Path, help="Output .gif path for one video")
    outputs.add_argument("--out-dir", type=Path, help="Output folder; default: beside each video")
    parser.add_argument("--width", type=positive_int, default=800, help="Maximum width in pixels (default: 800)")
    parser.add_argument("--fps", type=positive_float, default=12, help="Frames per second (default: 12)")
    parser.add_argument("--start", type=nonnegative_float, default=0, help="Start time in seconds (default: 0)")
    parser.add_argument("--duration", type=positive_float, help="Seconds to convert; default: the rest of the video")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing GIFs")
    args = parser.parse_args()

    sources: list[Path] = []
    for path in args.inputs:
        if path.is_dir():
            sources.extend(sorted(p.resolve() for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"))
        elif path.is_file() and path.suffix.lower() == ".mp4":
            sources.append(path.resolve())
        else:
            parser.error(f"Not an MP4 file or folder: {path}")
    sources = list(dict.fromkeys(sources))
    if not sources:
        parser.error("No MP4 files found")
    if args.output and (len(sources) != 1 or args.output.suffix.lower() != ".gif"):
        parser.error("--output requires exactly one input video and a .gif extension")

    destinations = []
    for source in sources:
        destination = source.with_suffix(".gif")
        if args.out_dir:
            destination = args.out_dir / destination.name
        destinations.append((args.output or destination).resolve())
    if len(set(destinations)) != len(destinations):
        parser.error("Input videos have matching names; use separate output folders to avoid collisions")
    try:
        ffmpeg = find_ffmpeg()
    except RuntimeError as exc:
        parser.exit(1, f"Error: {exc}\n")

    failures = 0
    for source, destination in zip(sources, destinations):
        try:
            convert(source, destination, ffmpeg, args)
            size_mb = destination.stat().st_size / (1024 * 1024)
            print(f"Saved {destination} ({size_mb:.2f} MB)")
        except (OSError, RuntimeError) as exc:
            failures += 1
            print(f"Error converting {source}: {exc}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
