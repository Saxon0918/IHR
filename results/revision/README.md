# Revision 原始实验结果

修订研究与旧E系列分别保存。每个完整run无损归档，逐文件路径、字节数和SHA256在
`file_index.jsonl.gz`中，归档级清单在`archive_manifest.json`中。失败、警告和不适用条件都保留。

在仓库根目录执行：

```bash
python results/restore_results.py --manifest results/revision/archive_manifest.json --verify-only
python results/restore_results.py --manifest results/revision/archive_manifest.json
```

恢复到原来的`revision_runs/...`路径，已有相同文件不会重写，遇到不同内容拒绝覆盖。
原E系列继续使用不带`--manifest`的默认命令，两组归档互不替换。
最新阶段结论与实际覆盖见[stage_report.md](../../reports/revision/stage_report.md)。
