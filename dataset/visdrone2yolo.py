"""Convert extracted VisDrone2019-DET data to YOLO without changing the source.

Input: root/VisDrone2019-DET-{train,val,test-dev}/{images,annotations}
Also accepts root/{train,val,test}/{images,annotations}.
Requires Pillow. Unlabelled test-challenge data is not used for evaluation.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil

from PIL import Image


CLASSES = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck',
           'tricycle', 'awning-tricycle', 'bus', 'motor']


def prepare_split(folder):
    records, stems, stats = [], set(), Counter()
    images = sorted(p for p in (folder / 'images').iterdir()
                    if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'})
    if not images:
        raise ValueError(f'No images: {folder / "images"}')
    for source in images:
        if source.stem.lower() in stems:
            raise ValueError(f'Duplicate label name: {source}')
        stems.add(source.stem.lower())
        annotation = folder / 'annotations' / (source.stem + '.txt')
        # Missing annotations are errors, not negative training images.
        if not annotation.is_file():
            raise FileNotFoundError(f'Missing annotation: {annotation}')
        with Image.open(source) as image:
            width, height = image.size
            image.verify()
        lines = []
        for number, raw in enumerate(annotation.read_text(encoding='utf-8-sig').splitlines(), 1):
            if not raw.strip():
                continue
            fields = raw.strip().rstrip(',').split(',')
            try:
                if len(fields) != 8:
                    raise ValueError('expected 8 fields for DET annotations')
                x, y, w, h = map(float, fields[:4])
                score, category, truncation, occlusion = map(int, fields[4:])
                if score not in (0, 1) or not 0 <= category <= 11:
                    raise ValueError('invalid score/category')
                if truncation not in (0, 1) or occlusion not in (0, 1, 2):
                    raise ValueError('invalid truncation/occlusion')
            except ValueError as exc:
                raise ValueError(f'{annotation}:{number}: {exc}') from exc
            if score == 0 or category in (0, 11):
                stats['ignored'] += 1
                continue
            if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
                stats['invalid'] += 1
                continue
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(width, x + w), min(height, y + h)
            if x2 <= x1 or y2 <= y1:
                stats['outside'] += 1
                continue
            stats['clipped'] += (x1, y1, x2, y2) != (x, y, x + w, y + h)
            box = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                   (x2 - x1) / width, (y2 - y1) / height)
            lines.append(f'{category - 1} ' + ' '.join(f'{v:.10f}' for v in box))
        stats['images'] += 1
        stats['boxes'] += len(lines)
        stats['empty'] += not lines
        records.append((source, lines))
    print(f'{folder.name}: ' + ', '.join(f'{key}={stats[key]}' for key in
          ('images', 'boxes', 'empty', 'ignored', 'invalid', 'outside', 'clipped')))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Extracted dataset parent directory')
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--mode', choices=['copy', 'symlink'], default='copy',
                        help='copy works on Windows; symlink saves disk space')
    parser.add_argument('--check-only', action='store_true', help='Validate without writing output')
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    if root == output or root in output.parents or output in root.parents:
        raise ValueError('Source and output must be separate, non-nested directories')
    if not args.check_only and output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    splits = {}
    for split, official in [('train', 'train'), ('val', 'val'), ('test', 'test-dev')]:
        candidates = [p for p in (root / f'VisDrone2019-DET-{official}', root / split) if p.is_dir()]
        if not candidates and split == 'test':
            continue
        if len(candidates) != 1:
            raise ValueError(f'{split}: expected exactly one split directory, found {candidates}')
        splits[split] = prepare_split(candidates[0])
    if args.check_only:
        print('Validation passed. No files written.')
        return
    # All annotations and image headers are checked before writing.
    output.mkdir(parents=True)
    for split, records in splits.items():
        image_dir, label_dir = output / 'images' / split, output / 'labels' / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        for source, lines in records:
            destination = image_dir / source.name
            if args.mode == 'symlink':
                destination.symlink_to(source)
            else:
                shutil.copy2(source, destination)
            (label_dir / (source.stem + '.txt')).write_text(
                '\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
    config = 'path: ' + json.dumps(output.as_posix(), ensure_ascii=False) + '\n'
    config += ''.join(f'{split}: images/{split}\n' for split in splits)
    config += 'nc: 10\nnames: ' + json.dumps(CLASSES) + '\n'
    (output / 'data.yaml').write_text(config, encoding='utf-8')
    print(f'Done. Train with data={output / "data.yaml"}')


if __name__ == '__main__':
    main()
