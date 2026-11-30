# VoltMate 电池安全官

> 面向社区/校园充电棚的电池安全研判系统：多源证据融合 + 可信降级 + 全链路回放
>
> 参加传智杯 AI 创新应用挑战赛 | 能力链 B01-B08 | S1-S5 场景验证

## 快速开始

### 1. 环境要求

- Python 3.10+
- pip

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env, 填入 LLM_API_KEY (可选, 无 Key 时使用模板解释)
```

### 4. 初始化数据库

```bash
python data/init_db.py
```

### 5. 启动服务

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

浏览器打开 http://localhost:8000

### 6. 运行回归测试

```bash
python tests/test_regression.py
```

## 项目结构

```
volmate/
├── app/
│   ├── main.py          # FastAPI 入口, 全部 API 路由
│   └── static/
│       └── index.html   # 四视图前端 (总览/演化/证据/回放)
├── data/
│   ├── init_db.py       # SQLite 建表 + 7天模拟器 (336点)
│   └── knowledge/       # 知识库 (GB 43854, GB 17761, 充电安全指南)
├── capabilities/
│   ├── weather.py       # B03: Open-Meteo 天气 API
│   ├── rag.py           # B04: 知识库切片 + 检索 + 引用
│   ├── tools.py         # B05: 4个标准工具 + 统一返回外壳
│   └── model.py         # B06: ML闭环 (特征/训练/评估/保存/推理)
├── evidence/
│   └── recorder.py      # B07: 证据记录 + 判定引擎 + LLM解释
├── scenarios/           # S1-S5 场景配置
├── tests/
│   └── test_regression.py  # 回归测试
├── models/              # 训练好的模型 (自动生成)
├── requirements.txt
├── .env.example
└── README.md
```

## 核心设计

### 判断与解释分离

- **风险等级**由确定性规则引擎产生 (judge 函数)
- **LLM 只做解释**, 必须引用 evidence_id, 不参与分级
- 生成后做一致性校验, 不一致回退模板解释

### 证据架构

七类证据 (BMS_STATE, BMS_HISTORY, WEATHER, KNOWLEDGE, MODEL_PREDICTION, CHARGE_PILE, USER_REPORT)
每条证据统一字段: evidence_id, run_id, type, source, observed_at, direction, weight, reliability, status, payload, citation

### 冲突与降级

- BMS 判正常但另有 ≥2 条独立证据指向风险 → conflict_flag, 至少 WATCH
- BMS 不可用且无历史 → UNKNOWN (无法判定)
- 知识无覆盖 → 明确"资料不足", 不编造

### 数据标识

| 标识 | 用在哪 |
|------|--------|
| SIMULATED | BMS 时序, 充电桩记录, 报修工单 |
| PUBLIC | 天气 API, 公开标准 |
| DERIVED_LABEL | B06 规则生成的标签 |
| MODEL_OUTPUT | 模型预测结果 |

## API 列表

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | /api/batteries/{id}/state | 当前状态 |
| GET | /api/batteries/{id}/history?hours=24 | 历史数据 |
| GET | /api/weather?location=南京 | 天气预报 |
| GET | /api/knowledge/search?query=... | 知识检索 |
| GET | /api/tools/definitions | 工具定义 |
| POST | /api/tools/call | 执行工具 |
| POST | /api/model/train | 训练模型 |
| GET | /api/model/predict?battery_id=... | 模型推理 |
| POST | /api/analyze | 完整分析 (证据→判定→解释) |
| GET | /api/runs/{run_id} | 回放 |

## 合规说明

- 全部电池数据为 SIMULATED 模拟数据, 不采集真实车主信息
- 不做远程断电或车辆控制, 只输出研判与建议
- 不替代消防、质检或厂家售后结论
- LLM API Key 通过环境变量配置, 不写死在代码中

## 技术栈

- Python 3.10+ / FastAPI / Uvicorn
- SQLite (持久化)
- Chart.js (前端图表)
- scikit-learn (传统 ML)
- Open-Meteo (免费天气 API, 无需 Key)

> AI生成
