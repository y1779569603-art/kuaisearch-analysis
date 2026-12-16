# KuaiSearch 电商搜索偏好分析

用 KuaiSearch 搜索日志构建用户画像，比较 M0、M1、M2 三种模型的点击预测与排序效果。Streamlit 看板提供分群分析和可追溯的问答工具。画像仅使用当前搜索会话之前的历史记录。

## 本地运行

以下命令适用于 Windows PowerShell，使用 Python 3.10。在项目根目录执行。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe build_duckdb.py
.\.venv\Scripts\python.exe train_and_eval.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

首次建库需要联网访问 [KuaiSearch 数据集](https://huggingface.co/datasets/benchen4395/KuaiSearch)。脚本默认随机抽取 5,000 名用户，种子为 42。原始缓存和生成的数据库保存在 `data/`，均不随仓库分发。训练脚本会更新数据库中的预测结果。重新建库或训练前请先关闭看板。

不填写 API Key 即可使用本地只读工具。使用大模型问答时，可在界面填写密钥和服务地址，或设置环境变量 `OPENAI_API_KEY` 和 `OPENAI_BASE_URL`。该模式会把问题及相关工具结果发送给所选模型服务。

## 其他脚本

- `explore_kuaisearch.py` 列出数据集文件，支持指定文件抽样检查。
- `ab_design.py` 估算 A/B 实验所需样本量和天数。
- `eval_agent.py` 默认在本地测试只读工具，传入 `--api_key` 后执行大模型问答评测。
