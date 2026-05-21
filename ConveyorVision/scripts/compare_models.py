"""模型对比测试工具

在同一张图片上对比新旧模型的识别结果"""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO


def test_model(model_path: Path, image_path: Path, conf: float = 0.2, iou: float = 0.45):
    """测试单个模型"""
    print(f"\n{'='*60}")
    print(f"🔬 测试模型: {model_path.name}")
    print(f"{'='*60}")

    try:
        model = YOLO(str(model_path))

        img = cv2.imread(str(image_path))
        if img is None:
            print(f"❌ 无法读取图片: {image_path}")
            return None

        results = model.predict(
            source=img,
            conf=conf,
            iou=iou,
            verbose=False
        )

        if not results or results[0].boxes is None:
            print("   未检测到任何目标")
            return []

        boxes = results[0].boxes
        detections = []

        print(f"\n📊 检测到 {len(boxes)} 个目标:")
        print(f"{'序号':<4} {'类别ID':<8} {'置信度':<10} {'坐标(x1,y1,x2,y2)'}")
        print("-" * 60)

        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            conf_score = float(boxes.conf[i].item())
            xyxy = [round(x, 1) for x in boxes.xyxy[i].tolist()]

            detections.append({
                'class_id': cls_id,
                'confidence': conf_score,
                'bbox': xyxy
            })

            print(f"{i+1:<4} {cls_id:<8} {conf_score*100:>6.1f}%     {xyxy}")

        # 统计信息
        if detections:
            best = max(detections, key=lambda x: x['confidence'])
            avg_conf = sum(d['confidence'] for d in detections) / len(detections)

            print(f"\n📈 统计:")
            print(f"   最高置信度: {best['confidence']*100:.1f}% (类别{best['class_id']})")
            print(f"   平均置信度: {avg_conf*100:.1f}%")
            print(f"   检测数量: {len(detections)}")

        return detections

    except Exception as e:
        print(f"❌ 错误: {e}")
        return None


def compare_models(models: list, image_path: Path, conf: float = 0.2, iou: float = 0.45):
    """对比多个模型"""
    print(f"\n{'🖼️'*30}")
    print(f"测试图片: {image_path.name}")
    print(f"参数: conf={conf}, iou={iou}")
    print(f"{'🖼️'*30}")

    all_results = {}

    for model_path in models:
        results = test_model(model_path, image_path, conf, iou)
        all_results[model_path.name] = results

    # 对比总结
    if len(all_results) >= 2:
        print(f"\n{'='*80}")
        print(f"📋 对比总结")
        print(f"{'='*80}")

        model_names = list(all_results.keys())
        print(f"\n{'指标':<20}", end='')
        for name in model_names:
            print(f" {name[:20]:>20}", end='')
        print()
        print("-" * (20 + 21 * len(model_names)))

        # 最高置信度
        print(f"{'最高置信度':<20}", end='')
        for name in model_names:
            results = all_results[name]
            if results:
                best_conf = max(r['confidence'] for r in results) * 100
                print(f" {best_conf:>19.1f}%", end='')
            else:
                print(f" {'N/A':>20}", end='')
        print()

        # 检测数量
        print(f"{'检测数量':<20}", end='')
        for name in model_names:
            results = all_results[name]
            count = len(results) if results else 0
            print(f" {count:>20}", end='')
        print()

        # 平均置信度
        print(f"{'平均置信度':<20}", end='')
        for name in model_names:
            results = all_results[name]
            if results:
                avg_conf = sum(r['confidence'] for r in results) / len(results) * 100
                print(f" {avg_conf:>19.1f}%", end='')
            else:
                print(f" {'N/A':>20}", end='')
        print()

        # 最佳模型推荐
        print(f"\n💡 建议:")
        best_model = max(
            model_names,
            key=lambda n: (max((r['confidence'] for r in all_results[n]), default=0))
        )
        print(f"   在此图片上，{best_model} 表现最好")


def main():
    parser = argparse.ArgumentParser(description='YOLO模型对比测试')
    parser.add_argument('-m', '--models', nargs='+', type=Path, required=True, help='要测试的模型文件')
    parser.add_argument('-i', '--image', type=Path, required=True, help='测试图片')
    parser.add_argument('--conf', type=float, default=0.2, help='置信度阈值')
    parser.add_argument('--iou', type=float, default=0.45, help='IoU阈值')

    args = parser.parse_args()

    if not args.image.exists():
        print(f"❌ 图片不存在: {args.image}")
        return

    compare_models(args.models, args.image, args.conf, args.iou)


if __name__ == '__main__':
    main()
