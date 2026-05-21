"""YOLO模型路径解绑工具

使用方法：
    python unbind_model.py --input models/model_20260429_022933.pt --output models/model_clean.pt
"""

from __future__ import annotations

import argparse
import torch
from pathlib import Path


def unbind_model(input_path: Path, output_path: Path) -> None:
    """
    解绑YOLO模型的原始训练路径
    
    原理：
    1. 加载原始模型
    2. 清除train_args中的绝对路径依赖
    3. 仅保留模型权重和结构
    4. 保存为新的"干净"模型
    """
    print(f"📂 加载模型: {input_path}")
    
    # 加载完整checkpoint
    ckpt = torch.load(str(input_path), map_location='cpu', weights_only=False)
    
    print(f"\n🔍 模型信息:")
    if 'model' in ckpt:
        model_info = ckpt['model']
        if hasattr(model_info, 'train_args'):
            train_args = model_info.train_args
            print(f"   训练数据集路径: {train_args.get('data', 'N/A')}")
            print(f"   训练日期: {train_args.get('date', 'N/A')}")
        elif isinstance(model_info, dict) and 'train_args' in model_info:
            train_args = model_info['train_args']
            print(f"   训练数据集路径: {train_args.get('data', 'N/A')}")
    
    # 方法1：清除train_args中的路径（保留其他参数）
    print("\n🧹 清理训练路径绑定...")
    
    if 'model' in ckpt:
        model = ckpt['model']
        
        if hasattr(model, 'train_args') and model.train_args:
            # 保存原始路径用于日志
            original_data = model.train_args.get('data', None)
            
            # 清除数据集路径绑定
            if 'data' in model.train_args:
                del model.train_args['data']
                print(f"   ✓ 已移除路径: {original_data}")
            
            # 可选：也清除其他可能包含路径的字段
            for key in ['project', 'name']:
                if key in model.train_args:
                    del model.train_args[key]
                    print(f"   ✓ 已移除: {key}")
        
        elif isinstance(model, dict) and 'train_args' in model:
            original_data = model['train_args'].get('data', None)
            
            if 'data' in model['train_args']:
                del model['train_args']['data']
                print(f"   ✓ 已移除路径: {original_data}")
    
    # 保存清理后的模型
    print(f"\n💾 保存清理后的模型: {output_path}")
    torch.save(ckpt, str(output_path))
    
    print("\n✅ 完成！新模型已解绑原路径")
    print(f"   输入文件: {input_path} ({input_path.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"   输出文件: {output_path} ({output_path.stat().st_size / 1024 / 1024:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(
        description='解绑YOLO模型的训练路径',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    python unbind_model.py -i models/old_model.pt -o models/clean_model.pt
    python unbind_model.py -i models/*.pt -o models/clean/
        """
    )
    
    parser.add_argument(
        '-i', '--input',
        type=Path,
        required=True,
        help='输入的YOLO模型文件(.pt)'
    )
    
    parser.add_argument(
        '-o', '--output',
        type=Path,
        required=True,
        help='输出的清理后模型文件(.pt)'
    )
    
    args = parser.parse_args()
    
    # 验证输入文件
    if not args.input.exists():
        raise FileNotFoundError(f"输入文件不存在: {args.input}")
    
    if not args.input.suffix == '.pt':
        raise ValueError(f"输入文件必须是.pt格式: {args.input}")
    
    # 确保输出目录存在
    args.output.parent.mkdir(parents=True, exist_ok=True)
    
    # 执行解绑
    unbind_model(args.input, args.output)


if __name__ == '__main__':
    main()
