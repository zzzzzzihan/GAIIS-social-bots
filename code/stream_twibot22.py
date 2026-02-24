import gzip
import pandas as pd
import numpy as np
from pathlib import Path

# 文件路径
desktop = Path.home() / 'Desktop'
gz_file = desktop / 'twibot-22.csv.gz'

print("="*60)
print("流式读取 TwiBot-22 压缩文件")
print("="*60)

# 方法1：只读前1000行快速查看
print("\n1. 读取前1000行（流式，不解压全部）...")
try:
    # 直接用 pd.read_csv 支持 .gz 文件
    df_sample = pd.read_csv(gz_file, compression='gzip', nrows=1000)
    print(f"✓ 成功读取 {len(df_sample)} 行")
    print(f"\n列名: {df_sample.columns.tolist()}")
    print(f"\n前5行:")
    print(df_sample.head())
    
    # 查看数据类型
    print(f"\n数据类型:")
    print(df_sample.dtypes)
    
    # 如果有label列，查看分布
    if 'label' in df_sample.columns:
        print(f"\n标签分布:")
        print(df_sample['label'].value_counts())
    
    # 查找时间列
    time_keywords = ['created', 'time', 'date', 'timestamp', 'tweet_created']
    time_cols = [col for col in df_sample.columns 
                 if any(kw in col.lower() for kw in time_keywords)]
    if time_cols:
        print(f"\n可能的时间列: {time_cols}")
        for col in time_cols[:3]:  # 只显示前3个
            print(f"  {col} 示例: {df_sample[col].iloc[0]}")
    
except Exception as e:
    print(f"❌ 读取失败: {e}")
    print("\n尝试使用 Python gzip 模块逐行读取...")
    
    # 方法2：逐行读取（更底层，适合格式不标准的情况）
    with gzip.open(gz_file, 'rt', encoding='utf-8') as f:
        # 读第一行（表头）
        header = f.readline().strip().split(',')
        print(f"表头: {header}")
        
        # 读前5行数据
        print("\n前5行数据:")
        for i in range(5):
            line = f.readline().strip()
            print(f"行{i+1}: {line[:200]}...")  # 只显示前200字符

print("\n" + "="*60)
print("这个脚本没有解压全部文件，只是流式读取")
print("所以很快就能看到结果")
print("="*60)