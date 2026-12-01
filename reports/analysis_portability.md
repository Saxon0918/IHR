# 分析脚本路径可移植修复

`reports/continuation_analysis.py` 在重分析共享拟合时，优先把已保存来源中的 `runs/...` 后缀解析到当前 `--root` 项目目录；只有当前项目不存在相应拟合文件时才保留原路径回退。审计输出保留原始 `shared_fit_source`，另列实际解析位置及解析方式。原始 run、诊断、拟合参数及其 SHA 均未修改。

本次只重新执行了共享拟合参数身份核查：使用 `/Users/saxon.zhu/PycharmProjects/IHR` 下已保存结果，140/140 对参数 SHA 一致，140/140 对均从当前目标项目的 `runs/` 读取，0 对从旧 `/private/tmp` 暂存目录读取。140 份原始诊断核查前后字节一致；相对路径解析也已验证。明细见 `reports/analysis_portability_audit.json`。

没有重新运行推断、统计汇总或图表导出。历史分析和图表 manifest 所记录的分析脚本 SHA 仍对应原版 `reports/archive/continuation_analysis_original.py`：`b493b97fb499b3304ee63b13c4ac84f01e8114c678dc9cca5b9a9a4cff2696fb`。当前可移植版本 SHA 为 `c02fd769b7a6b2cef0ab1ec2fbd91920b87ee6a454ec5e0678f0758496322458`。

恢复结果归档后，从项目根目录指定相应 Python 环境可运行：

```sh
PYTHONPATH=src python reports/continuation_analysis.py --root . --output reports/continuation_analysis_reproduced
```

上述命令为后续重分析说明；本次迁移未执行该统计命令。
