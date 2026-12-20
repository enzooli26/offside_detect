# 边线 V012 代码结构与阅读指南

从一次操作入手。点击「开始分析」时，浏览器把视频和五项配置交给本机服务。服务创建任务，调用分析流程，把候选、预览和视频写入任务目录。网页再按原视频帧号读取证据。要查自动画线为什么偏，先看 `broadcast/position.py`。要查拖动滑轨为什么没有切换画面，先看 `static/timeline.js`。

下文源码路径均相对于 [src/offside_detect](../../src/offside_detect)。项目根目录的 [launch_web.pyw](../../launch_web.pyw) 负责双击启动和复用兼容的本机服务。

## 1　转播分析的执行顺序

[分析入口](../../src/offside_detect/broadcast/pipeline.py) 是 `broadcast.analyze`。一次任务创建一个 `Detector`，在该视频内共用推理结果。不同任务的球点缓存和球员编号互相独立。

| 顺序 | 要查看的功能 | 从哪里开始读 |
| --- | --- | --- |
| 1 | 校验五个可选模块及本地模型 | [config.py](../../src/offside_detect/broadcast/config.py) 的 `Modules.parse`、`validate`。权重校验和 ONNX 会话在 [weights.py](../../src/offside_detect/broadcast/weights.py) |
| 2 | 采样、分割草地、白顶帽找球、补偿镜头运动 | [sampling.py](../../src/offside_detect/broadcast/sampling.py) 的 `scan`、`turf`、`ball_spots`、`motion` |
| 3 | 球员检测和球衣分队 | [players.py](../../src/offside_detect/broadcast/players.py) 的 `players`、`assign_colors`、`check_kit`。增强检测和补球点在 [football.py](../../src/offside_detect/broadcast/football.py) |
| 4 | 可选的全片球员跟踪 | [tracking.py](../../src/offside_detect/broadcast/tracking.py) 的 `Tracker.update`。在扫描期间按原帧率运行，切镜后重新关联 |
| 5 | 从轨迹筛选传球候选 | [flight.py](../../src/offside_detect/broadcast/flight.py) 的 `flights`、`proposals` 产生候选，`pipeline.rank` 按接触距离等条件筛选 |
| 6 | 可选的逐帧触球精检 | [contact.py](../../src/offside_detect/broadcast/contact.py) 的 `refine` 在候选附近检查球与脚点如何分离，证据不足时回退 |
| 7 | 选取身体部位、确定方向与透视 | [pose.py](../../src/offside_detect/broadcast/pose.py) 定位关节，[perspective.py](../../src/offside_detect/broadcast/perspective.py) 合并场线、估计消失点并从同镜头邻帧补线 |
| 8 | 排序、选接球人和防守参考点、比较球的位置 | [position.py](../../src/offside_detect/broadcast/position.py) 的 `position_evidence` 负责自动选择，`compare` 计算界限、像素差和误差带 |
| 9 | 自动标记、视频导出和手工复核 | [renderer.py](../../src/offside_detect/broadcast/renderer.py) 输出标记视频。[review.py](../../src/offside_detect/broadcast/review.py) 通过 `adjudicate` 复用位置计算并检查半场 |

**坐标与判读**　候选的 `frame` 是从 0 开始的原视频帧号。采样步长见 `evidence.sample_stride`。接球人 A、防守参考点 D、球 B 和参考线使用 `review_size` 对应的分析图像坐标。前端点击时把显示坐标换回分析坐标。自动画线至少需要两条可靠场线，人工只标一条线时使用平行近似。

自动排序沿用可见异色对手中最靠近球门的一人作为 D，依赖门将与外场球员分队的假设。人工复核应结合守门员实际位置确认倒数第二名对手。若球更靠前，界限取球。像素差反映位置关系，实际参与比赛及是否犯规仍需人工判断。

## 2　网页从选片到保存

| 操作 | 前端 | 本机服务 |
| --- | --- | --- |
| 启动与恢复任务 | [app.js](../../src/offside_detect/static/app.js) 初始化、发起任务、轮询进度。[ui.js](../../src/offside_detect/static/ui.js) 封装请求和提示 | [web/server.py](../../src/offside_detect/web/server.py) 处理 HTTP 路由和静态资源 |
| 选本机样本或拖入文件 | [source.js](../../src/offside_detect/static/source.js) 切换预览 | [web/workspace.py](../../src/offside_detect/web/workspace.py) 创建任务、接收上传和调度分析 |
| 配置传统或增强模块 | [modules.js](../../src/offside_detect/static/modules.js) 管理预设、模型状态和按钮 | `broadcast/config.py` 校验可选值，基准脚本共用这些选项 |
| 浏览候选和切帧 | [timeline.js](../../src/offside_detect/static/timeline.js) 更新列表与提示。[canvas.js](../../src/offside_detect/static/canvas.js) 解码画面、绘制骨架与标线，忽略过期图像请求 | `GET /api/jobs/{id}/frames/{frame}` 按原视频帧号读取 |
| 标点、保存和导出 | [review.js](../../src/offside_detect/static/review.js) 组织标点和提交。[state.js](../../src/offside_detect/static/state.js) 保存会话、视图和草稿 | `POST /api/jobs/{id}/review` 交给 `Workspace.adjudicate`，由 [web/media.py](../../src/offside_detect/web/media.py) 写入报告 |

自动候选保存在 `events`，人工记录保存在 `reviews`。同一帧再次保存会替换该帧的复核记录。临时草稿只保存在浏览器内存里。网页导出的视频保留自动结果，人工画面用「保存画面」另存 PNG。

页面布局在 [index.html](../../src/offside_detect/static/index.html)。[app.css](../../src/offside_detect/static/app.css) 按顺序加载基础样式、查看器、设置面板和响应式布局。新增脚本或样式时同步更新 `web/server.py` 的静态资源列表。页面使用浏览器原生模块，直接通过本机服务运行。

## 3　固定机位和已有标注

固定机位使用球场坐标，单位是米。网页普通上传固定走转播分析。以下入口保留给固定机位分析、命令行和合成演示。

- **固定全景**　[fixed/automatic.py](../../src/offside_detect/fixed/automatic.py) 计算背景，调用 `field.py` 标定球场、`tracking.py` 关联轨迹、`passes.py` 查找并评估传球。机位和球场条件不足时限制自动判断。
- **已有标注**　[cli.py](../../src/offside_detect/cli.py) 调用 [fixed/pipeline.py](../../src/offside_detect/fixed/pipeline.py) 读取事件和轨迹。`models.py` 定义数据，`geometry.py` 变换坐标，`rules.py` 计算位置，`renderer.py` 生成鸟瞰画面。
- **合成演示**　[web/demo.py](../../src/offside_detect/web/demo.py) 生成示例视频和标注，再走已有标注流程。批量生成测试用传球视频由 [tools/controlled.py](../../tools/controlled.py) 负责。

## 4　入口与回归检查

保留 `offside-detect`、`offside-web`、`python -m offside_detect.web` 和两个模型安装命令。包根目录的 `football.py`、`pose.py`、`position.py` 等文件转发旧导入。新增算法请修改对应子目录中的实现。历史报告的代码路径以各自版本为准。

在项目根目录安装依赖后运行以下命令。最后一条需要本机已有 8 段样本。

```powershell
python -m unittest discover -s tests -v
python tools/controlled.py
python tools/benchmark.py --offside-only --render --min-speedup 1
```

[tests](../../tests) 按模块组织。模型选择看 `test_modules.py`，传球精检看 `test_contact.py`，透视、姿态、跟踪分别看 `test_perspective.py`、`test_pose.py`、`test_tracking.py`。转播流程、固定机位规则、网页和旧版导入分别看 `test_broadcast.py`、`test_rules.py`、`test_web.py`、`test_imports.py`。数据集准备、常规基准和外部视频评估分别见 [fetch_clips.py](../../tools/fetch_clips.py)、[benchmark.py](../../tools/benchmark.py)、[holdout.py](../../tools/holdout.py)。
