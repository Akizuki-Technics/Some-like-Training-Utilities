# AI 拟合经验算法（CSV 联通前后端）

## 结构
- backend/app.py: Flask 后端，/api/step 训练一步并记录 CSV，提供静态 CSV 与前端
- backend/model.py: 线性模型 y = w1*T + w2*V + b，梯度下降
- data/*.csv: 运行时生成/追加
- frontend/index.html: Chart.js 面板
- requirements.txt: 依赖

## 运行
1. Python 3.9+，安装依赖：
   ```bash
   pip install -r requirements.txt
   ```
2. 可选环境变量：
   - EXPECTED_TEMP: 期望温度（默认 50.0）
   - LEARNING_RATE: 学习率（默认 1e-3）
3. 启动后端：
   ```bash
   python backend/app.py
   ```
4. 打开浏览器访问 http://localhost:5000
5. 在页面输入 当前温度 和 电压，点击“提交一步 /step”。折线图自动每 2s 刷新。

## CSV 格式
- data/history.csv: timestamp, step, expected_temp, current_temp, voltage, predicted_next_temp, suggested_voltage, loss
- data/loss.csv: step, loss
- data/weights.csv: step, w1, w2, b

## 说明
- 建议电压 = (期望温度 - w1*当前温度 - b) / w2（若 w2≈0 则返回 0）
- 可根据业务约束对电压进行裁剪范围。
