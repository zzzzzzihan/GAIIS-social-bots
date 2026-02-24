#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run SDE Model with TwiBot-22 Based Synthetic Data
使用合理的理论参数（跳过参数估计）
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# 添加之前的 SDE 模型代码
sys.path.append('.')
try:
    from social_bot_sde_model import SocialBotSDE
except:
    # 如果导入失败，定义最小版本
    class SocialBotSDE:
        def __init__(self, params):
            self.params = params
        
        def simulate(self, H0, R0, D0, T, N, n_paths=100, seed=42):
            np.random.seed(seed)
            dt = T / N
            time = np.linspace(0, T, N+1)
            
            H_paths = np.zeros((n_paths, N+1))
            R_paths = np.zeros((n_paths, N+1))
            D_paths = np.zeros((n_paths, N+1))
            
            H_paths[:, 0] = H0
            R_paths[:, 0] = R0
            D_paths[:, 0] = D0
            
            for i in range(N):
                for j in range(n_paths):
                    H, R, D = H_paths[j, i], R_paths[j, i], D_paths[j, i]
                    
                    # Drift terms
                    drift_H = self.params['r_H'] * H * (1 - H/self.params['K_H']) \
                              - self.params['beta'] * H * R - self.params['gamma'] * H * D
                    drift_R = self.params['r_R'] * R * (1 - R/self.params['K_R']) \
                              + self.params['mu'] * R - self.params['eta'] * R * D
                    drift_D = self.params['epsilon'] * H * R - self.params['zeta'] * D \
                              + self.params['theta'] * D * (1 - D)
                    
                    # Diffusion terms
                    diff_H = self.params['sigma_H'] * H
                    diff_R = self.params['sigma_R'] * R
                    diff_D = self.params['sigma_D'] * D * (1 - D)
                    
                    # Euler-Maruyama
                    dW_H = np.random.normal(0, np.sqrt(dt))
                    dW_R = np.random.normal(0, np.sqrt(dt))
                    dW_D = np.random.normal(0, np.sqrt(dt))
                    
                    H_paths[j, i+1] = H + drift_H * dt + diff_H * dW_H
                    R_paths[j, i+1] = R + drift_R * dt + diff_R * dW_R
                    D_paths[j, i+1] = D + drift_D * dt + diff_D * dW_D
                    
                    # Bounds
                    H_paths[j, i+1] = max(H_paths[j, i+1], 0)
                    R_paths[j, i+1] = max(R_paths[j, i+1], 0)
                    D_paths[j, i+1] = np.clip(D_paths[j, i+1], 0, 1)
            
            return {'time': time, 'H': H_paths, 'R': R_paths, 'D': D_paths}
        
        def compute_statistics(self, sim_data):
            return {
                'time': sim_data['time'],
                'H_mean': np.mean(sim_data['H'], axis=0),
                'H_q5': np.percentile(sim_data['H'], 5, axis=0),
                'H_q95': np.percentile(sim_data['H'], 95, axis=0),
                'R_mean': np.mean(sim_data['R'], axis=0),
                'R_q5': np.percentile(sim_data['R'], 5, axis=0),
                'R_q95': np.percentile(sim_data['R'], 95, axis=0),
                'D_mean': np.mean(sim_data['D'], axis=0),
                'D_q5': np.percentile(sim_data['D'], 5, axis=0),
                'D_q95': np.percentile(sim_data['D'], 95, axis=0)
            }

# =============================================================================
# 1. 加载生成的数据
# =============================================================================
data_dir = Path.home() / 'Desktop' / 'SDE_Model_Data'
data_file = data_dir / 'sde_input_from_labels.npz'

print("="*60)
print("加载 TwiBot-22 基础时间序列数据")
print("="*60)

data = np.load(data_file)
time = data['time']
H_t = data['H_t']
R_t = data['R_t']
D_t = data['D_t']

print(f"时间点数: {len(time)}")
print(f"时间范围: {time[0]:.1f} 到 {time[-1]:.1f} 天")
print(f"H(t) 范围: [{H_t.min():.3f}, {H_t.max():.3f}]")
print(f"R(t) 范围: [{R_t.min():.3f}, {R_t.max():.3f}]")
print(f"D(t) 范围: [{D_t.min():.3f}, {D_t.max():.3f}]")

# =============================================================================
# 2. 使用合理的理论参数（跳过有问题的参数估计）
# =============================================================================
print("\n使用合理的理论参数...")

params = {
    # Human parameters
    'r_H': 0.3,      # Human growth rate
    'K_H': 1.0,      # Carrying capacity
    'alpha': 0.5,    # Bot interference
    'beta': 0.4,     # Bot-induced departure
    'gamma': 0.2,    # False-positive induced departure
    
    # Bot parameters
    'r_R': 0.5,      # Bot growth rate
    'K_R': 1.0,      # Bot carrying capacity
    'delta': 0.3,    # Human interference
    'mu': 0.1,       # External injection
    'eta': 0.8,      # Detector efficiency
    
    # Detector parameters
    'epsilon': 0.6,  # Learning rate
    'zeta': 0.2,     # Decay rate
    'theta': 0.3,    # Self-learning
    
    # Noise intensities
    'sigma_H': 0.1,
    'sigma_R': 0.15,
    'sigma_D': 0.05,
    
    # Correlations
    'rho_HR': 0.0,
    'rho_HD': 0.0,
    'rho_RD': 0.0
}

print("参数设置:")
for key, value in params.items():
    print(f"  {key}: {value}")

model = SocialBotSDE(params)

# =============================================================================
# 3. 运行蒙特卡洛模拟
# =============================================================================
print("\n运行蒙特卡洛模拟...")

# 用数据的最后一天作为初始条件
H0 = H_t[-1]
R0 = R_t[-1]
D0 = D_t[-1]
T = 50  # 预测未来50天
N = 500
n_paths = 100

print(f"初始条件: H0={H0:.3f}, R0={R0:.3f}, D0={D0:.3f}")
print(f"预测时长: {T} 天, 路径数: {n_paths}")

sim_data = model.simulate(H0, R0, D0, T, N, n_paths=n_paths, seed=42)

# 计算统计量
stats_dict = model.compute_statistics(sim_data)

# =============================================================================
# 4. 可视化：真实数据 vs 模拟
# =============================================================================
print("\n生成对比图...")

fig, axes = plt.subplots(3, 1, figsize=(14, 10))

# 人类活动
ax = axes[0]
ax.plot(time, H_t, 'b-', linewidth=2, label='Historical (TwiBot-22 based)')
ax.plot(time[-1] + stats_dict['time'], stats_dict['H_mean'], 
        'r--', linewidth=2, label='SDE Prediction (mean)')
ax.fill_between(time[-1] + stats_dict['time'], 
                 stats_dict['H_q5'], stats_dict['H_q95'],
                 color='red', alpha=0.2, label='90% CI')
ax.axvline(x=time[-1], color='gray', linestyle=':', alpha=0.7)
ax.set_ylabel('Human Activity H(t)')
ax.set_title('(a) Human Activity: Historical + SDE Prediction')
ax.legend(loc='best')
ax.grid(True, alpha=0.3)
ax.set_xlim(0, time[-1] + T)

# 机器人活动
ax = axes[1]
ax.plot(time, R_t, 'b-', linewidth=2, label='Historical (TwiBot-22 based)')
ax.plot(time[-1] + stats_dict['time'], stats_dict['R_mean'], 
        'r--', linewidth=2, label='SDE Prediction (mean)')
ax.fill_between(time[-1] + stats_dict['time'], 
                 stats_dict['R_q5'], stats_dict['R_q95'],
                 color='red', alpha=0.2, label='90% CI')
ax.axvline(x=time[-1], color='gray', linestyle=':', alpha=0.7)
ax.set_ylabel('Bot Activity R(t)')
ax.set_title('(b) Bot Activity: Historical + SDE Prediction')
ax.legend(loc='best')
ax.grid(True, alpha=0.3)
ax.set_xlim(0, time[-1] + T)

# 检测器强度
ax = axes[2]
ax.plot(time, D_t, 'b-', linewidth=2, label='Historical (TwiBot-22 based)')
ax.plot(time[-1] + stats_dict['time'], stats_dict['D_mean'], 
        'r--', linewidth=2, label='SDE Prediction (mean)')
ax.fill_between(time[-1] + stats_dict['time'], 
                 stats_dict['D_q5'], stats_dict['D_q95'],
                 color='red', alpha=0.2, label='90% CI')
ax.axvline(x=time[-1], color='gray', linestyle=':', alpha=0.7)
ax.set_xlabel('Time (days)')
ax.set_ylabel('Detector Strength D(t)')
ax.set_title('(c) Detector Response: Historical + SDE Prediction')
ax.legend(loc='best')
ax.grid(True, alpha=0.3)
ax.set_xlim(0, time[-1] + T)

plt.suptitle('SDE Model Validation with TwiBot-22 Based Synthetic Data\n'
             f'(Human: {sum(H_t>0.5)/len(H_t):.1%} time, Bot: {sum(R_t>0.1)/len(R_t):.1%} time)',
             fontsize=14)
plt.tight_layout()

# =============================================================================
# 5. 保存所有格式
# =============================================================================
output_dir = data_dir / 'sde_results_fixed'
output_dir.mkdir(exist_ok=True)

# PDF
fig.savefig(output_dir / 'sde_validation_fixed.pdf', format='pdf', dpi=600, bbox_inches='tight')
print(f"  ✓ PDF saved")

# PNG
fig.savefig(output_dir / 'sde_validation_fixed.png', format='png', dpi=600, bbox_inches='tight')
print(f"  ✓ PNG saved")

# SVG (矢量图)
fig.savefig(output_dir / 'sde_validation_fixed.svg', format='svg', bbox_inches='tight')
print(f"  ✓ SVG saved")

# EPS
fig.savefig(output_dir / 'sde_validation_fixed.eps', format='eps', bbox_inches='tight')
print(f"  ✓ EPS saved")

plt.show()

print(f"\n✅ 完成！结果保存至: {output_dir}")
print(f"   现在打开 SVG 文件查看矢量图效果")