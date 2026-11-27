#!/usr/bin/env python3
"""Resize the approved PropScan artwork into the iOS and Mac icon catalogs.

Run from any directory; uses macOS sips without changing the selected artwork.
"""

import json
from pathlib import Path
import subprocess


APP = Path(__file__).resolve().parents[1]
SOURCE = APP.parents[1] / "notes/design/2026-09-23_propscan_icon/propscan-icon-concept-v5.png"
INFO = {"author": "xcode", "version": 1}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def resize(destination, pixels):
    subprocess.run(
        ["/usr/bin/sips", "-z", str(pixels), str(pixels), str(SOURCE), "--out", str(destination)],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    for platform in ("iOS", "Mac"):
        catalog = APP / platform / "Assets.xcassets"
        iconset = catalog / "AppIcon.appiconset"
        iconset.mkdir(parents=True, exist_ok=True)
        if not (catalog / "Contents.json").exists():
            write_json(catalog / "Contents.json", {"info": INFO})
        if platform == "iOS":
            resize(iconset / "AppIcon-1024.png", 1024)
            images = [{"filename": "AppIcon-1024.png", "idiom": "universal", "platform": "ios", "size": "1024x1024"}]
        else:
            images = []
            generated = set()
            for size in (16, 32, 128, 256, 512):
                for scale in (1, 2):
                    pixels = size * scale
                    filename = f"AppIcon-{pixels}.png"
                    if pixels not in generated:
                        resize(iconset / filename, pixels)
                        generated.add(pixels)
                    images.append({"filename": filename, "idiom": "mac", "size": f"{size}x{size}", "scale": f"{scale}x"})
        write_json(iconset / "Contents.json", {"images": images, "info": INFO})
        print(f"{platform}: {len(images)} icon entries written to {iconset}")


if __name__ == "__main__":
    main()
