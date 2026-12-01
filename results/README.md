# 已运行实验的完整原始结果

代码、分析报告、CSV和25张最终图直接保存在仓库中。完整`runs/`包含约3GB、五万多个文件，
其中单个JSON超过GitHub普通Git的100MiB限制，因此按每次运行无损保存为`archives/*.tar.gz`。
`archive_manifest.json`列出各运行、源码SHA、状态、体积和归档SHA256；`file_index.jsonl.gz`
保存每个原始文件的相对路径、字节数及SHA256。没有删除失败、未收敛或资源跳过记录。

在仓库根目录执行（仅需Python 3.11+标准库）：

```bash
python results/restore_results.py --verify-only
python results/restore_results.py
```

第一条读取、解压并核对每个文件但不写入结果。第二条恢复原来的`runs/...`与
`data/processed/...`路径，因此原报告和`results_manifest.json`的路径继续有效。
已有相同文件会保留；发现不同内容时拒绝覆盖。可使用`--destination /path/to/project`恢复到其他位置。
恢复后需要约3GB空间；Git中保持压缩归档，本地展开目录继续按`.gitignore`忽略。

本包包含首轮与后续全部10次原始run，以及六个真实窗口的固定预处理输入；E0结果在`reports/e0/`
及归档中。来源原始下载文件、第三方作者代码和解释器依赖缓存仍不入库，来源与固定版本见
`docs/real_data_provenance.md`、`input_provenance/cornell_download_manifest.json`及下载脚本。

实验结束不表示全部拟合收敛。最新结论及实际覆盖见[总报告](../reports/continuation_report.md)，
原`inconclusive_or_no_go`不变。压缩结果是同一批输出的保存形式，不增加独立实验样本数。
