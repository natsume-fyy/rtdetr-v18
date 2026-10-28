"""RT-DETR size evaluation on YOLO-format datasets (original-image bbox areas).

Example:
    python val_size.py
Dependency: pip install pycocotools
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


# 在这里修改模型权重和数据集 YAML 路径，也支持填写绝对路径。
# 相对路径以本脚本所在目录为基准。
SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / 'runs/train/no_weights_r18/weights/best.pt'
DATA_PATH = SCRIPT_DIR / '/root/autodl-tmp/rtdetr-v18/dataset/data.yaml'


def evaluate_sizes(dataset, predictions, max_dets=100):
    """Evaluate all categories using COCO matching, including out-of-range ignores.

    Returns ratios in [0, 1]; None means no ground truth for that area range.
    COCO includes both endpoints, so exactly 32**2/96**2 belongs to both
    adjacent ranges. Areas here are bbox width * height, not mask areas.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if max_dets < 1:
        raise ValueError('max_dets must be positive')
    if not dataset['images']:
        raise ValueError('No images to evaluate')
    gt = COCO()
    gt.dataset = {'info': {}, **dataset}
    gt.createIndex()
    if predictions:
        dt = gt.loadRes(predictions)
    else:  # loadRes([]) is not supported by pycocotools.
        dt = COCO()
        dt.dataset = {**gt.dataset, 'annotations': []}
        dt.createIndex()
    evaluator = COCOeval(gt, dt, 'bbox')
    evaluator.params.maxDets = [max_dets]
    evaluator.evaluate()
    evaluator.accumulate()

    def mean_valid(values):
        valid = values[values > -1]
        return float(valid.mean()) if valid.size else None

    rows = []
    for index, (label, bounds) in enumerate(zip(evaluator.params.areaRngLbl, evaluator.params.areaRng)):
        precision = evaluator.eval['precision'][:, :, :, index, 0]
        recall = evaluator.eval['recall'][:, :, index, 0]
        rows.append({
            'size': label,
            # NumPy area comparisons can make sum() return np.int64.
            'instances': int(sum(bounds[0] <= a['area'] <= bounds[1] for a in dataset['annotations'])),
            'AP50-95': mean_valid(precision),
            'AP50': mean_valid(precision[np.isclose(evaluator.params.iouThrs, 0.5)]),
            'AP75': mean_valid(precision[np.isclose(evaluator.params.iouThrs, 0.75)]),
            'AR50-95': mean_valid(recall),
            'max_dets': max_dets,
        })
    return rows


def make_size_validator(max_dets=100):
    """Delay model imports so metric tests and --help need no model dependencies."""
    from ultralytics.models.rtdetr.val import RTDETRValidator
    from ultralytics.utils import LOGGER

    class SizeValidator(RTDETRValidator):
        def init_metrics(self, model):
            super().init_metrics(model)
            self.args.save_json = False  # This script performs its own COCO evaluation.
            self.size_dataset = {
                'images': [], 'annotations': [],
                'categories': [{'id': int(k), 'name': v} for k, v in self.names.items()],
            }
            self.size_predictions = []

        def update_metrics(self, preds, batch):
            for si, pred in enumerate(preds):
                image_id = len(self.size_dataset['images']) + 1
                height, width = map(int, batch['ori_shape'][si])
                self.size_dataset['images'].append({
                    'id': image_id, 'file_name': str(batch['im_file'][si]),
                    'height': height, 'width': width,
                })
                mask = batch['batch_idx'] == si
                classes = batch['cls'][mask].detach().cpu().numpy().reshape(-1)
                boxes = batch['bboxes'][mask].detach().cpu().numpy().astype(float)
                # RT-DETR validation stretches images: labels are normalized xywh.
                for cls, (cx, cy, bw, bh) in zip(classes, boxes):
                    bw, bh = bw * width, bh * height
                    self.size_dataset['annotations'].append({
                        'id': len(self.size_dataset['annotations']) + 1,
                        'image_id': image_id, 'category_id': int(cls),
                        'bbox': [cx * width - bw / 2, cy * height - bh / 2, bw, bh],
                        'area': bw * bh, 'iscrowd': 0,
                    })
                native = pred.detach().cpu().numpy().astype(float).copy()
                native[:, [0, 2]] *= width / self.args.imgsz
                native[:, [1, 3]] *= height / self.args.imgsz
                for x1, y1, x2, y2, score, cls in native:
                    self.size_predictions.append({
                        'image_id': image_id, 'category_id': int(cls),
                        'bbox': [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                        'score': float(score),
                    })
            super().update_metrics(preds, batch)

        def finalize_metrics(self, *args, **kwargs):
            super().finalize_metrics(*args, **kwargs)
            rows = evaluate_sizes(self.size_dataset, self.size_predictions, max_dets)
            self.metrics.size_metrics = rows
            report = {
                'area_basis': 'original-image bbox width * height (pixels squared)',
                'area_ranges': {'small': [0, 1024], 'medium': [1024, 9216], 'large': [9216, 1e10]},
                'boundary_rule': 'Both endpoints included, following COCOeval',
                'model': str(self.args.model), 'data': str(self.args.data),
                'split': self.args.split, 'imgsz': self.args.imgsz,
                'metrics': rows,
            }
            (self.save_dir / 'size_metrics.json').write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
            with (self.save_dir / 'size_metrics.csv').open('w', newline='', encoding='utf-8-sig') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            LOGGER.info('\nSize metrics (0-1; N/A = no ground truth; maxDets=%d)' % max_dets)
            LOGGER.info('%10s %10s %12s %12s %12s %12s' %
                        ('Size', 'Instances', 'AP50-95', 'AP50', 'AP75', 'AR50-95'))
            for row in rows:
                values = ['N/A' if row[k] is None else f'{row[k]:.4f}'
                          for k in ('AP50-95', 'AP50', 'AP75', 'AR50-95')]
                LOGGER.info('%10s %10d %12s %12s %12s %12s' %
                            (row['size'], row['instances'], *values))
            LOGGER.info(f'Size metrics saved to {self.save_dir}')

    return SizeValidator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=str(MODEL_PATH), help='Trained RT-DETR weights (.pt)')
    parser.add_argument('--data', default=str(DATA_PATH), help='YOLO dataset YAML')
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='val')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--device', default=None, help='e.g. 0 or cpu')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--max-dets', type=int, default=100, help='COCO cap per image/category')
    parser.add_argument('--project', default='runs/val')
    parser.add_argument('--name', default='size_eval')
    args = parser.parse_args()
    if args.max_dets < 1:
        parser.error('--max-dets must be positive')
    for path in (args.model, args.data):
        if not Path(path).is_file():
            parser.error(f'File does not exist: {path}')
    try:
        import pycocotools.cocoeval  # noqa: F401
    except ImportError:
        parser.error('Missing dependency: python -m pip install pycocotools')
    from ultralytics import RTDETR

    model = RTDETR(args.model)
    options = vars(args).copy()
    options.pop('model')
    max_dets = options.pop('max_dets')
    model.val(validator=make_size_validator(max_dets), plots=False, **options)


if __name__ == '__main__':
    main()
