"""YOLO模型诊断工具

分析模型文件内部信息，对比新旧模型差异

使用方法:
    python diagnose_models.py --models models/model_20260425_210537.pt models/model_20260429_022933.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def analyze_model(model_path: Path) -> Dict[str, Any]:
    """
    深度分析YOLO模型文件
    
    Returns:
        包含模型详细信息的字典
    """
    import torch
    from ultralytics import YOLO
    
    result = {
        'file_path': str(model_path),
        'file_name': model_path.name,
        'file_size_mb': round(model_path.stat().st_size / 1024 / 1024, 2),
        'exists': model_path.exists(),
    }
    
    if not model_path.exists():
        result['error'] = '文件不存在'
        return result
    
    print(f"\n{'='*60}")
    print(f"📂 分析模型: {model_path.name}")
    print(f"{'='*60}")
    
    # 1. 加载checkpoint获取元数据
    try:
        ckpt = torch.load(str(model_path), map_location='cpu', weights_only=False)
        
        # 基本信息
        print(f"\n📋 基本信息:")
        print(f"   文件大小: {result['file_size_mb']} MB")
        
        if 'model' in ckpt:
            model = ckpt['model']
            
            # 训练参数（关键！）
            if hasattr(model, 'train_args') and model.train_args:
                train_args = dict(model.train_args)
                result['train_args'] = train_args
                
                print(f"\n🎯 训练配置 (train_args):")
                
                # 数据集路径
                data_path = train_args.get('data', 'N/A')
                result['dataset_path'] = data_path
                print(f"   📁 数据集路径: {data_path}")
                
                # 训练参数
                important_keys = [
                    'epochs', 'batch', 'imgsz', 'patience',
                    'device', 'optimizer', 'lr0', 'lrf',
                    'weight_decay', 'warmup_epochs', 'warmup_momentum',
                    'box', 'cls', 'dfl', 'mosaic', 'mixup',
                    'copy_paste', 'degrees', 'translate', 'scale',
                    'shear', 'perspective', 'flipud', 'fliplr',
                    'hsv_h', ' hsv_s', ' hsv_v'
                ]
                
                for key in important_keys:
                    if key in train_args:
                        val = train_args[key]
                        result[f'train_{key}'] = val
                        print(f"   ⚙️ {key}: {val}")
            
            elif isinstance(model, dict):
                if 'train_args' in model:
                    result['train_args'] = model['train_args']
                    print(f"   训练参数: {list(model['train_args'].keys())}")
            
            # 类别信息（最关键！）
            if hasattr(model, 'names') and model.names:
                names = list(model.names)
                result['class_names'] = names
                result['num_classes'] = len(names)
                
                print(f"\n🏷️ 类别定义 ({len(names)}类):")
                for idx, name in enumerate(names[:10]):  # 只显示前10个
                    print(f"   [{idx}] {name}")
                if len(names) > 10:
                    print(f"   ... 还有 {len(names)-10} 个类别")
            
            # 模型结构
            if hasattr(model, 'model'):
                model_obj = model.model
                result['model_type'] = type(model_obj).__name__
                
                # 获取层数
                if hasattr(model_obj, 'model'):
                    num_layers = len(model_obj.model)
                    result['num_layers'] = num_layers
                    print(f"\n🏗️ 模型结构:")
                    print(f"   类型: {result['model_type']}")
                    print(f"   层数: {num_layers}")
        
        # 训练指标
        if 'metrics' in ckpt or ('model' in ckpt and hasattr(ckpt['model'], 'metrics')):
            metrics = ckpt.get('metrics', None) or (ckpt['model'].metrics if hasattr(ckpt['model'], 'metrics') else None)
            
            if metrics:
                result['training_metrics'] = {}
                print(f"\n📊 训练指标:")
                
                metric_names = [
                    'precision', 'recall', 'map50', 'map50-95',
                    'fitness', 'epoch'
                ]
                
                for name in metric_names:
                    if hasattr(metrics, name):
                        val = getattr(metrics, name)
                        if hasattr(val, 'item'):
                            val = val.item()
                        result['training_metrics'][name] = val
                        print(f"   {name}: {val:.4f}" if isinstance(val, float) else f"   {name}: {val}")
        
        # 日期信息
        if 'date' in ckpt:
            result['date'] = ckpt['date']
            print(f"\n📅 训练日期: {ckpt['date']}")
        elif 'model' in ckpt and hasattr(ckpt['model'], 'date'):
            result['date'] = ckpt['model'].date
            print(f"\n📅 训练日期: {ckpt['model'].date}")
            
    except Exception as e:
        result['error'] = str(e)
        print(f"\n❌ 分析失败: {e}")
    
    return result


def compare_models(models_info: List[Dict[str, Any]]) -> None:
    """对比多个模型的差异"""
    
    if len(models_info) < 2:
        print("\n⚠️ 至少需要2个模型进行对比")
        return
    
    print(f"\n{'='*80}")
    print(f"🔍 模型对比分析")
    print(f"{'='*80}")
    
    m1, m2 = models_info[0], models_info[1]
    
    print(f"\n📊 对比: {m1['file_name']} vs {m2['file_name']}")
    
    # 1. 文件大小
    print(f"\n📦 文件大小:")
    print(f"   {m1['file_name']}: {m1.get('file_size_mb', 'N/A')} MB")
    print(f"   {m2['file_name']}: {m2.get('file_size_mb', 'N/A')} MB")
    diff = m1.get('file_size_mb', 0) - m2.get('file_size_mb', 0)
    if abs(diff) > 1:
        print(f"   差异: {diff:+.2f} MB {'(较大)' if diff > 0 else '(较小)'}")
    
    # 2. 类别数量（最关键！）
    c1 = m1.get('num_classes', 0)
    c2 = m2.get('num_classes', 0)
    print(f"\n🏷️ 类别数量:")
    print(f"   {m1['file_name']}: {c1} 类")
    print(f"   {m2['file_name']}: {c2} 类")
    
    if c1 != c2:
        print(f"   ❌ **严重问题**：类别数量不一致！这将导致识别完全错误！")
    else:
        print(f"   ✅ 类别数量一致")
        
        # 对比每个类别的名称
        names1 = m1.get('class_names', [])
        names2 = m2.get('class_names', [])
        
        if names1 and names2:
            mismatches = []
            for i, (n1, n2) in enumerate(zip(names1, names2)):
                if n1 != n2:
                    mismatches.append((i, n1, n2))
            
            if mismatches:
                print(f"\n   ❌ **严重问题**：发现 {len(mismatches)} 个类别名称不匹配：")
                for idx, n1, n2 in mismatches[:5]:
                    print(f"      [{idx}] '{n1}' → '{n2}'")
                if len(mismatches) > 5:
                    print(f"      ... 还有 {len(mismatches)-5} 个不匹配")
            else:
                print(f"   ✅ 所有类别名称一致")
    
    # 3. 训练配置差异
    t1 = m1.get('train_args', {})
    t2 = m2.get('train_args', {})
    
    if t1 and t2:
        print(f"\n⚙️ 训练配置差异:")
        
        all_keys = set(list(t1.keys()) + list(t2.keys()))
        important_params = ['data', 'epochs', 'batch', 'imgsz', 'lr0', 'mosaic', 'mixup']
        
        for key in sorted(all_keys):
            if key in important_params or key.startswith(('hsv_', 'box', 'cls')):
                v1 = t1.get(key, 'N/A')
                v2 = t2.get(key, 'N/A')
                
                if v1 != v2:
                    print(f"   🔀 {key}:")
                    print(f"      {m1['file_name'][:15]}: {v1}")
                    print(f"      {m2['file_name'][:15]}: {v2}")
    
    # 4. 数据集路径
    d1 = m1.get('dataset_path', 'N/A')
    d2 = m2.get('dataset_path', 'N/A')
    
    print(f"\n📁 数据集路径:")
    print(f"   {m1['file_name']}: {d1}")
    print(f"   {m2['file_name']}: {d2}")
    
    if d1 != d2 and d1 != 'N/A' and d2 != 'N/A':
        print(f"   ℹ️ 使用不同的数据集训练")
    
    # 5. 性能指标对比
    met1 = m1.get('training_metrics', {})
    met2 = m2.get('training_metrics', {})
    
    if met1 or met2:
        print(f"\n📈 性能指标:")
        
        for key in ['precision', 'recall', 'map50', 'map50-95']:
            v1 = met1.get(key)
            v2 = met2.get(key)
            
            if v1 is not None and v2 is not None:
                print(f"   {key}:")
                print(f"      {m1['file_name'][:15]}: {v1:.4f}")
                print(f"      {m2['file_name'][:15]}: {v2:.4f}")
                
                diff_pct = ((v2 - v1) / v1 * 100) if v1 != 0 else 0
                if abs(diff_pct) > 5:
                    status = "✅ 提升" if diff_pct > 0 else "❌ 下降"
                    print(f"      变化: {diff_pct:+.1f}% {status}")
    
    # 6. 关键诊断建议
    print(f"\n💡 诊断建议:")
    
    issues = []
    
    if c1 != c2:
        issues.append("❌ 类别数量不一致 - 这是最严重的问题，会导致识别结果完全错误")
    
    names1 = m1.get('class_names', [])
    names2 = m2.get('class_names', [])
    if names1 != names2:
        issues.append("❌ 类别名称/顺序不一致 - class_index映射错误会导致识别到错误的物品")
    
    if d1 != d2 and 'N/A' not in [d1, d2]:
        issues.append("⚠️ 使用不同数据集训练 - 可能导致特征分布差异")
    
    met1_map = met1.get('map50', 0) or 0
    met2_map = met2.get('map50', 0) or 0
    if met1_map > 0 and met2_map > 0 and met2_map < met1_map * 0.95:
        issues.append(f"⚠️ 新模型mAP下降 {(met1_map-met2_map)/met1_map*100:.1f}% - 可能过拟合或数据质量问题")
    
    if not issues:
        issues.append("✅ 未发现明显配置问题 - 问题可能在推理参数或运行环境")
        issues.append("💡 建议：检查置信度阈值、IoU设置、输入图像质量")
    
    for i, issue in enumerate(issues, 1):
        print(f"   {i}. {issue}")


def main():
    parser = argparse.ArgumentParser(
        description='YOLO模型诊断工具 - 分析并对比模型差异',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    python diagnose_models.py -m models/model_old.pt models/model_new.pt
    python diagnose_models.py -m models/*.pt
        """
    )
    
    parser.add_argument(
        '-m', '--models',
        nargs='+',
        type=Path,
        required=True,
        help='要分析的YOLO模型文件（支持多个）'
    )
    
    parser.add_argument(
        '-o', '--output',
        type=Path,
        default=None,
        help='将结果保存为JSON文件'
    )
    
    args = parser.parse_args()

    # 分析所有模型
    results = []
    for model_path in args.models:
        info = analyze_model(model_path)
        results.append(info)
    
    # 如果有多个模型，进行对比
    if len(results) >= 2:
        compare_models(results)
    
    # 可选：保存为JSON
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2, default=str)
        print(f"\n💾 结果已保存到: {args.output}")
    
    print(f"\n{'='*60}")
    print("✅ 诊断完成")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
