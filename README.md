# offside_detect

面向固定机位球场视频的足球越位辅助检测项目。中文本地网页工作台支持单视频自动分析试用。

## 无需终端的使用方式（V007）

在 Windows 资源管理器中双击项目根目录的 **`启动越位分析.vbs`**，工作台会在浏览器打开，不显示终端窗口。本机已具备 Python、OpenCV 和 NumPy，无需增加网页依赖。

1. 选择一个固定机位比赛视频，点击「开始分析」。
2. 查看传球候选、地面位置提示或复核原因，下载 MP4 和 JSON 报告。
3. 点击事件对照画面。需要导入标注时，可展开「使用已有标注」并同时提供两个 JSON。

素材和生成结果保存在本机 `.local/web-jobs/`。自动分析使用可见场线与脚点近似。两段 TeamTrack 鱼眼样本实测均进入场线标定复核，输出原画面视频及报告。详见 [V007 单视频分析](docs/design/03_v007_video_only.md)。

## 首版设计与原型

- [V004：首版系统设计](docs/design/01_v004_initial_system_design.md)：讨论确认的工作流、模块技术路线、鸟瞰输出与误判边界。
- 原型命令行读取球场标定 JSON 和传球/跟踪 JSON，生成鸟瞰 MP4。JSON 当前由人工或外部检测模块提供，系统尚不自动识别所有传球。

开发者仍可使用 CLI：`python -m pip install -e .` 后运行 `offside-detect --help`；网页服务入口为 `offside-web`。当前要求 Python 3.10+、OpenCV 和 NumPy。

## 技术调研

- [V006：两段本地实验视频](docs/research/04_v006_local_video_samples.md)：已下载的固定侧视足球短片、来源、验证与使用范围；视频保存在本机 `.local/samples/`。

- [V002：固定机位足球视频越位检测技术分析](docs/research/01_fixed_camera_offside_technical_survey.md)：规则、已有技术、推荐架构、精度边界和验证计划。
- [V002：来源与检索记录](docs/research/02_sources_and_search_log.md)：论文版本、实际阅读范围、来源限制与检索过程。

初步路线：固定相机标定、球员检测跟踪、人工确认触球时刻、地面位置候选提示与人工复核。地面近似不等于完整身体位置判断，最终是否构成越位犯规还需规则语义确认。

## 工作记录与版本

- [工作日志](WORK_LOG.md)：目标、关键决策、变更、验证与后续事项。
- [协作约定](AGENTS.md)：完成版本的记录、提交和 GitHub 同步要求。
- 每个完成版本通过独立 Git 提交保存，可在 [GitHub 提交历史](https://github.com/enzooli26/offside_detect/commits/main/) 查看、比较或恢复。

程序版本 V007 / 0.3.0。样本文档版本 V006。协作约定初始版本 V001。
