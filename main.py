import argparse
from pathlib import Path

from src.pipeline import export_texture_maps, generate_texture_maps


def main() -> None:
    parser = argparse.ArgumentParser(description="Photo to PBR texture maps")
    parser.add_argument("--input", required=True, help="Input photo")
    parser.add_argument("--output", type=Path, default=None, help="Output folder")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument(
        "--crop", nargs=4, type=int, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM")
    )
    parser.add_argument("--no-lighting", action="store_true")
    parser.add_argument("--no-seamless", action="store_true")
    parser.add_argument("--normal-strength", type=float, default=8.0)
    args = parser.parse_args()

    # Use the input filename as the default output folder.
    output_dir = args.output or Path("outputs") / "textures" / Path(args.input).stem

    maps = generate_texture_maps(
        args.input,
        size=args.size,
        crop=tuple(args.crop) if args.crop else None,
        correct_lighting=not args.no_lighting,
        seamless=not args.no_seamless,
        normal_strength=args.normal_strength,
    )

    export_texture_maps(maps, output_dir)
    print(f"Generated four texture maps and preview in {output_dir}/")


if __name__ == "__main__":
    main()
