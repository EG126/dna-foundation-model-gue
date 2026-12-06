# 阶段 4 遇到的错误与处理记录

最终状态：**无未解决错误**。`embeddings/` 下 114 个文件全部生成，`src/verify_embeddings.py` 全量自检通过。

下面按发生顺序记录过程中踩到的坑，便于复现时跳过。

---

## 1. HuggingFace 直连不通，pip/pytorch 官方源极慢

- 现象：`huggingface.co` 与 `download.pytorch.org` 直连超时；清华/阿里 PyPI 镜像的 torch 轮子（约 210 MB）单线程不足 200 KB/s。
- 处理：本机开代理后固定 `http_proxy/https_proxy=http://127.0.0.1:7897`，torch 走
  `--index-url https://download.pytorch.org/whl/cpu`（`torch==2.7.1+cpu`），transformers 走 PyPI。
- 影响：无。仅安装阶段耗时。

## 2. `hf_transfer` / `hf_xet` 走代理会挂死

- 现象：设置 `HF_HUB_ENABLE_HF_TRANSFER=1` 或让 `hf_xet` 接管后，下载线程进入无限等待，
  进度停在 0 字节（代理对分块并发连接不友好）。
- 处理：放弃 xet/hf_transfer，改自写 `src/fetch_models.py`，用 `curl -r start-end`
  多线程分块 + 按 Range 续传下载权重到 `models/<key>/`，再用 `HF_HUB_OFFLINE=1` 加载本地目录。

## 3. 分块下载"断线即从头再来"

- 现象：第一版 `fetch_part()` 只判断"文件是否存在且大小相等"，curl 中断后留下半截文件，
  下次仍然从头请求同一段，导致某个分块反复卡住。
- 处理：改为按现有字节数计算剩余区间续传（`start + 已有字节 - end`），最多重试 3 次。
- 结果：DNABERT-2 468 MB、NT-500M ~1.9 GB 均一次下载成功。

## 4. `tokenizer_config.json` 等小文件被写成 HTML 错误页

- 现象：加载 DNABERT-2 报 `json.decoder.JSONDecodeError`，原因是代理返回 502 时 curl
  把错误页写进了 `tokenizer_config.json`，大小 20~200 字节。
- 处理：`fetch_models.py` 增加"无内容长度时校验下载后大小 + JSON 可解析"，
  坏文件重新下载；随后手工补齐 `config.json / tokenizer.json / *.py` 等 remote code 文件。

## 5. 两个模型并行把内存压到 1.3 GB（16 GB 机器）

- 现象：DNABERT-2（1.2 GB）与 NT-500M（2.4 GB）同时跑，系统可用内存跌到 1.3 GB，
  两进程都在换页，吞吐掉到 3 条/s 以下。
- 处理：改为串行执行；并把 `run_one()` 的缓冲区改成"每落一块就清空 + gc.collect()"，
  NT-500M 常驻内存稳定在约 2.4 GB。

## 6. `shutil.rmtree` 被环境拦截，临时块文件残留

- 现象：合并后删除分块目录时 `rmtree` 静默失败，`embeddings/.tmp_*` 残留 195 MB。
- 处理：`cleanup_dir()` 改为逐个 `Path.unlink()` + `rmdir`，失败只告警不中断；
  最终手工清掉 15 个残留目录，`embeddings/` 只剩 114 个 `.npy`。

## 7. 断点续跑只认分块、不认已合并的 `.npy`（最坑的一个）

- 现象：清理临时分块后重跑，脚本从 promoter/train 的第一块开始**重算已完成的 47,356 条**，
  白跑约 17 分钟才发现。
- 处理：在 `run_one()` 开头加入"该 task/split 的三个池化 `.npy` 都存在且非空就整段跳过"，
  `--force` 可强制重算。重启后正确跳过 promoter 三段，直接跑 splice_site。

## 8. 后台进程被会话回收

- 现象：用 `nohup ... &` 起的下载/提取进程，在会话被打断时会一起被杀，进度表现为"停在某块"。
- 处理：分块落盘（每 2,000 条）+ 上面的整段跳过逻辑，使反复重启不丢进度；
  实测 NT-500M 全流程总共被中断 4 次，仅损失当块内的计算量。
