# 边线 · 足球越位分析工作台 V012

用 OpenCV 和 NumPy 从比赛短片中筛选疑似传球，辅助复核接球人是否越过位置线。默认支持移动转播镜头，也保留固定全场鸟瞰和已有标注导入。默认使用传统视觉，自动划线使用多场线透视，可选 YOLO Pose、卡尔曼滤波及 ByteTrack。视频仅在本机 CPU 上分析。

## 代码导航

按功能查找实现、调用顺序和测试入口，见[代码结构与阅读指南](docs/design/07_code_map.md)。转播分析从 [broadcast/pipeline.py](src/offside_detect/broadcast/pipeline.py) 的 `analyze` 开始，网页从 [static/app.js](src/offside_detect/static/app.js) 开始。

## 开始使用

在 Windows 上双击 **`启动越位分析.vbs`**。首次部署需 Python 3.10+，在项目目录运行 `python -m pip install -e .` 安装依赖。也可以执行 `offside-web` 启动网页，`offside-detect --help` 查看原有标注分析命令。

1. 拖入比赛短片，点击「开始分析」。网页固定使用转播镜头自动筛选与划线。本机有 Kaggle 视频时可直接选样本。无素材时可运行合成演示，查看已有标注模式。
2. 选一个候选，用左右键或滑块核对队友触球帧。漏检时可直接选任意帧。鼠标悬停可放大局部。
3. 确认进攻方向和半场。核对或点选接球人脚点 A、倒数第二名对手脚点 D 和球的地面位置 B。沿禁区前沿、中线或球门线选两点，最好再选第二条与它实际平行的场线。
4. 点击「计算并保存复核」。正值表示脚点沿进攻方向越过界限，误差带内显示「接近位置线」。导出 JSON 可同时查看原始候选和复核。MP4 保留自动标记，手动画线用「保存画面」导出 PNG。

原视频副本与结果位于 `.local/web-jobs/`。切换帧时页面暂存标记，刷新前请保存。关闭服务后文件仍保留，重新启动需重新导入。使用结束后可通过网页右上角电源按钮关闭服务。

**适用边界**　优先选取能看清球、球场线和完整防线的侧视绿茵场短片。自动位置提示依赖接球人、方向和对手排序等假设。脚点不能代表头、躯干和所有有效部位，实际参与、干扰、重新开始比赛等规则需人工核查。系统无法独立作出正式越位犯规判罚。

## 转播镜头的检测模块

在「比赛素材 → 检测模块」逐项选择，或点「全部增强」「恢复传统」。本机样本和自行上传的视频都支持独立配置。自动划线始终要求至少两条可靠场线，场线不足时保留候选供手动标记。固定全景、已有标注和合成演示沿用原流程。

| 模块 | 传统（默认） | 增强 |
| --- | --- | --- |
| 足球检测 | 白顶帽与亮点轨迹 | YOLO 球点与白顶帽融合，结合多帧观测评分 |
| 球员检测 | 形态学、连通域 | YOLO26n 人框，框底估计脚点，沿用球衣分队 |
| 传球时刻 | 从轨迹起点回推约 0.12 秒 | 在前后约半秒按原帧率跟踪，检查球是否远离同一球员，证据不足保留原帧 |
| 部位定位 | 脚点 | YOLOv8n Pose，候选帧骨架与有效部位近似投影 |
| 球员跟踪 | 逐帧精检窗口内关联 | 卡尔曼滤波，或 ByteTrack + 卡尔曼滤波，全片逐帧编号 |

逐帧精检和两种全片跟踪都可以独立启用。若要启用 YOLO，在项目目录执行 `python -m pip install -e ".[enhanced]"`，重启工作台，按需点击「下载检测模型」「下载姿态模型」。也可分别运行 `python -m offside_detect.football` 和 `python -m offside_detect.pose`。[足球模型](https://huggingface.co/lukasiktar11/football-player-detector2) 约 9.8 MB，[姿态模型](https://huggingface.co/Xenova/yolov8n-pose) 约 13.5 MB。两者均标注 AGPL-3.0，下载后校验并保存在 `.local/models/`。模型不可用时仍可使用传统算法。

V012 在 8 段越位视频上全增强找到 55 个传球候选，其中 13 个满足自动划线条件。选择第 8 段本机样本并点击「全部增强」，可查看多场线投影、骨架与编号。球员排序假设防线和门将已正确分队，单机位姿态仅提供近似地面位置。详见 [V012 实现与验证](docs/design/06_v012_perspective_pose_tracking.md)。

## V011 历史结果

在同一组 8 段 Kaggle 短片上，V011 传统、单开精检、两项 YOLO、全部增强分别命中 6、6、7、9 个粗标触球点（共 10 个，要求时间误差 ≤250 ms 且球点误差 ≤32 px）。传统和全增强含导出分别耗时 25.52 秒和 100.38 秒，候选由 40 个增加到 54 个。详见 [V011 方案、复现命令和局限](docs/design/05_v011_modules.md)。

## V008 实测与传统流程复现

使用 [Kaggle Video_Clips v9](https://www.kaggle.com/datasets/husseinshaban/offside-clips)。在 i9-13900H 上，40 段视频共 363.51 秒，检测和生成复核视频用时 136.39 秒。其中 8 段越位视频共 110.04 秒，两轮含导出分别用时 24.22 和 24.61 秒。10 个手工粗标触球点中，9 个在前后 250 毫秒内有轨迹候选，同时满足 32 像素位置条件的有 6 个。这些数字衡量候选定位，不能推算越位判罚准确率。

```powershell
python tools/fetch_clips.py
python tools/benchmark.py --offside-only --render --min-speedup 1
python tools/benchmark.py --render
python tools/controlled.py
python -m unittest discover -s tests -v
```

下载脚本检查数据集版本与文件摘要。原始媒体许可范围不清，仓库只提供代码、测量记录和来源。详见 [V008 方法、实测与域外结果](docs/design/04_v008_classical_review.md) 及 [逐片数据](benchmarks/results_v008.json)。

## 设计和版本记录

- [V010 详细实验报告](docs/reports/experiment_v010.md)（[Word 版](docs/reports/experiment_v010.docx)）逐项说明八项功能，附合成传球过程图、脚点投影验算和[实拍标点偏差实验](benchmarks/example_v010.json)。
- [V009 实验报告](docs/reports/experiment_v009.md)（[Word 版](docs/reports/experiment_v009.docx)）介绍 V008 各项功能的技术选择、迭代过程与[躯干宽度筛选对照实验](benchmarks/width_v009.json)。
- [V007 单视频分析与固定机位要求](docs/design/03_v007_video_only.md)
- [V006 TeamTrack 两段本地样本](docs/research/04_v006_local_video_samples.md)
- [V004 系统设计与鸟瞰输出](docs/design/01_v004_initial_system_design.md)
- [V002 技术调研](docs/research/01_fixed_camera_offside_technical_survey.md) · [检索记录](docs/research/02_sources_and_search_log.md)
- [工作日志](WORK_LOG.md) · [协作约定](AGENTS.md) · [GitHub 提交历史](https://github.com/enzooli26/offside_detect/commits/main/)

程序版本 V012 / 0.6.0。
