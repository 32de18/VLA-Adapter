# Bug修复报告：Action反归一化导致负值问题

## 问题描述

在训练 `piper_pick_cocacola_eef` 数据集时，发现：
- **训练数据**：action的最后一维（gripper）值范围为 `[0.0, 1.0]`，没有负值
- **预测结果**：出现了小于0的负值

## 根本原因

### 1. 反归一化公式错误

在两个文件中发现了相同的bug：
- `prismatic/extern/hf/modeling_prismatic.py` 第822行
- `pretrained_models/configs/modeling_prismatic.py` 第822行

**错误的代码：**
```python
actions = 0.5 * (normalized_actions + 1) * (action_high - action_low + 1e-8) + action_low
```

**问题：**
- 公式中多了 `+ 1e-8`，导致反归一化后的值略微超出原始范围
- 对于gripper维度 `[0, 1]`，当模型预测的归一化值略小于 -1 时（例如 -1.01），会产生负值：
  ```
  x = 0.5 * (-1.01 + 1) * (1.0 - 0.0 + 1e-8) + 0.0
  x = 0.5 * (-0.01) * 1.00000001
  x = -0.005  ← 负值！
  ```

### 2. 缺少边界保护

模型在训练过程中可能预测出超出 `[-1, 1]` 范围的归一化值，但代码没有对此进行clip处理。

## 数据流程分析

### 归一化（训练时）
在 `prismatic/vla/datasets/rlds/utils/data_utils.py` 第81行：
```python
normalized = 2 * (x - low) / (high - low) - 1  # 范围: [-1, 1]
```

对于gripper维度 `[0, 1]`：
- `x = 0.0` → `normalized = -1.0`
- `x = 1.0` → `normalized = 1.0`

### 反归一化（推理时）
**正确的公式应该是：**
```python
x = 0.5 * (normalized + 1) * (high - low) + low
```

## 修复方案

### 修改内容

1. **移除多余的 `1e-8`**
2. **添加clip操作**，确保归一化值在 `[-1, 1]` 范围内

**修复后的代码：**
```python
def _unnormalize_actions(self, normalized_actions, unnorm_key=None):
    """Unnormalize actions using dataset statistics"""
    action_norm_stats = self.get_action_stats(unnorm_key)

    if ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS:
        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["min"], dtype=bool))
        action_high, action_low = np.array(action_norm_stats["max"]), np.array(action_norm_stats["min"])
    elif ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS_Q99:
        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))
        action_high, action_low = np.array(action_norm_stats["q99"]), np.array(action_norm_stats["q01"])
    else:
        raise ValueError("Unsupported action/proprio normalization type detected!")

    # Clip normalized actions to [-1, 1] to prevent out-of-range predictions
    normalized_actions_clipped = np.clip(normalized_actions, -1.0, 1.0)
    
    actions = np.where(
        mask,
        0.5 * (normalized_actions_clipped + 1) * (action_high - action_low) + action_low,
        normalized_actions_clipped,
    )

    return actions
```

### 修改的文件

1. ✅ `prismatic/extern/hf/modeling_prismatic.py`
2. ✅ `pretrained_models/configs/modeling_prismatic.py`

## 验证结果

运行测试脚本 `test_normalization_fix.py`：

```
边界情况测试:
归一化值 -> 旧版反归一化 -> 新版反归一化
 -1.00 -> 0.000000 -> 0.000000
 -1.01 -> -0.005000 -> 0.000000  ← 旧版产生负值，新版正确
 -1.10 -> -0.050000 -> 0.000000  ← 旧版产生负值，新版正确
  0.00 -> 0.500000 -> 0.500000
  0.99 -> 0.995000 -> 0.995000
  1.00 -> 1.000000 -> 1.000000
  1.01 -> 1.005000 -> 1.000000  ← 旧版超出范围，新版正确
  1.10 -> 1.050000 -> 1.000000  ← 旧版超出范围，新版正确
```

## 影响范围

### 受影响的数据集
所有使用 `NormalizationType.BOUNDS` 或 `NormalizationType.BOUNDS_Q99` 的数据集：
- PIPER (包括 `piper_pick_cocacola_eef`)
- BEHAVIOR
- LIBERO
- ALOHA
- BRIDGE
- CALVIN

### 影响程度
- **轻微影响**：对于大部分维度，`1e-8` 的影响很小
- **严重影响**：对于gripper等范围较小的维度（如 `[0, 1]`），当模型预测值超出 `[-1, 1]` 时会产生明显错误的负值或超出范围的值

## 建议

1. ✅ **立即修复**：已修复两个文件中的bug
2. 🔄 **重新评估**：建议使用修复后的代码重新评估已训练的模型
3. 📊 **监控预测值**：在推理时可以添加日志，监控归一化值是否经常超出 `[-1, 1]` 范围
4. 🎯 **训练改进**：如果发现模型经常预测超出范围的值，可以考虑：
   - 在训练时添加正则化
   - 使用tanh激活函数限制输出范围

## 测试建议

在重新训练或评估前，建议：
1. 运行 `python3 test_normalization_fix.py` 验证修复
2. 使用修复后的代码重新进行推理测试
3. 检查gripper维度的预测值是否在合理范围内

---

**修复日期**: 2025-11-21  
**修复人员**: Cascade AI Assistant  
**影响版本**: 所有使用BOUNDS归一化的版本
