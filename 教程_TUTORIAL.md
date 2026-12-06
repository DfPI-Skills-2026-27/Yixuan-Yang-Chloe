# Sound Object Machine 声音物件机 · 使用教程

这个项目由两部分组成，按课程的工作流排列：

| 部分 | 文件 | 作用 |
|---|---|---|
| **Jupyter notebook** | `Sound_Object_Machine.ipynb` | 从数据收集开始，一步步完成收集、文件库、模型分析、你自己的转译脚本、导出界面数据、连接 Ollama 和 Blender MCP |
| **网站** | `server.py` + `web/` | 读取 notebook 生成的全部数据，可以搜索、浏览文件库，选一段声音让机器生成 3D 物件 |

课程的主线是 `数据收集 → manifest → 模型分析 → CSV/JSON → 界面`，notebook 就是按这个顺序写的。写法和三周的课件一致：说明文字、`STUDENT CHOICE` 变量、显式下载模型权重、每步存成 CSV 或 JSON。

> 按老师的要求，notebook 和网站界面都是英文的。

---

## 一、文件夹结构

```
sound_object_machine/
├── Sound_Object_Machine.ipynb   ← 从这里开始
├── server.py, start.command     ← 网站
├── config.py                    ← notebook 和网站共用的路径和设置
├── machine/                     ← 机器的各个部件
│   ├── translate.py             你的"声音 → 物件"规则（notebook 第 6B 节会写入这个文件）
│   ├── blender_builder.py       在 Blender 里程序化建模、打光、渲染
│   ├── blender_bridge.py        MCP 连接（使用你在 Codex 里注册的 Blender MCP）
│   ├── agent.py                 Ollama 代理
│   ├── imagegen.py              Stable Diffusion 概念图
│   ├── clip_tools.py            CLIP
│   └── pipeline.py              网站上的 7 个步骤、搜索、文件库
├── web/                         ← 网页（含离线版 three.js）
└── som_data/                    ← 运行 notebook 后生成的所有数据
    ├── library/                 文件库：images / sounds / texts + 三个 manifest
    ├── analysis/                模型分析结果
    ├── drawings/sounds/         画画机器生成的声音图
    ├── objects/                 每一个生成的物件
    ├── sam3d/                   （可选）SAM 3D 模型
    └── checkpoints/             模型权重
```

---

## 二、准备（只做一次）

**1. Blender 和 MCP**：你已经装好并连上了 Codex。用的时候先打开 Blender，确认 MCP 在运行（Edit → Preferences → Add-ons → MCP，显示 Server is running）。

**2. Ollama**（这周作业也要求安装）：到 https://ollama.com 下载并打开，然后在终端运行：

```bash
ollama pull llama3.2
```

**3. Chrome 浏览器**：notebook 用 Selenium 抓取 Met 网站时需要它（W1 用的也是 Chrome）。

**4. 安装运行环境**：把 zip 解压到桌面，打开终端，逐行运行：

```bash
cd ~/Desktop/sound_object_machine
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

最后一行要下载几个 GB，大约 5–10 分钟。

---

## 三、运行 notebook

**每次打开**：

```bash
cd ~/Desktop/sound_object_machine
source .venv/bin/activate
jupyter lab
```

浏览器会打开 Jupyter，双击 `Sound_Object_Machine.ipynb`。从上到下依次按 **Shift + Enter** 运行每个格子。

| 章节 | 做什么 | 第一次大约用时 |
|---|---|---|
| 0 Setup | 导入、建立文件夹 | 1 分钟 |
| 1A Images | **Selenium 抓取 Met 网站**（W1 方法）找到物品，再用 **Met API**（W2 方法）下载公有领域图片和信息；不够时用 API 补足。默认 20 个词 × 14 张 = 280 张 | 10–15 分钟 |
| 1B Sounds | 下载 ESC-50 声音库，每类取 6 段，共 300 段；可以加入你自己的录音 | 3–5 分钟 |
| 1C Texts | 把标题、材质、文化、声音类别整理成文本数据集，并画出词频图（改编自 W3 练习 A1） | 几秒 |
| 2 File library | **文件库展示**：文件夹结构和数量、每个搜索词一行的图片总览、每个声音家族的波形总览 | 1 分钟 |
| 3 Sounds | MediaPipe 识别声音 + 你自己的测量（响度、密度、明亮度、起伏） | 1–2 分钟 |
| 4 Images | CLIP 搜索、自动标签、颜色分析、CLIP 地图；YOLOE 用你自己定义的类别检测 | 5–10 分钟 |
| 5 Cross-modal | 从一段声音找到对应的画（声音 → 文字 → 图像） | 几秒 |
| 6A Drawing machine | **你的画画机器**：每段声音画成一张圆形乐谱图 | 1 分钟 |
| 6B Object grammar | **你的物件规则**：声音 + 图片 → 3D 物件配方 | 几秒 |
| 7 Bundle | 检查给网站用的数据包 | 几秒 |
| 8 Ollama | 本地代理给物件起名、写描述 | 10–30 秒 |
| 9 Concept image | Stable Diffusion 画概念图（第一次下载约 2.5 GB） | 第一次几分钟 |
| 10 Blender MCP | 测试 MCP 连接 → 在你打开的 Blender 里建出物件 → 后台渲染效果图和三视图 | 1–2 分钟 |
| 11 Website | 启动网站，点链接打开 | 几秒 |

**可以改的地方**都标着 `STUDENT CHOICE`，例如：

- `QUERIES`：图片搜索词（决定图片库的内容）
- `IMAGES_PER_QUERY`、`SOUNDS_PER_CLASS`：数据集大小
- `SOUND_TO_INSPECT`、`SOUND_CLASS`：要仔细看的声音
- `TEXT_QUERY`：CLIP 搜索句子
- `PROJECT_CLASSES`：YOLOE 要找的东西

**想加入自己录的声音**：把 `.wav` 文件放进 `som_data/library/sounds/my_recordings/`，从 1B 开始重新运行。

**中途出错也没关系**：数据会保存，重新运行同一个格子会接着做，已下载的不会重复下载。

---

## 四、使用网站

在 notebook 第 11 节点链接打开（或在终端运行 `bash start.command`），网址是 http://127.0.0.1:8000 。顶部有两个页面：

**Machine（机器）**

- 左侧搜索框可以同时搜声音、图片、文本和已生成的物件。
- 每段声音可以 ▶ 试听，点 **Make** 开始生成，**Surprise me** 随机选一段。
- 右侧依次显示 7 个步骤：Listen（含声音图）→ Find（拼贴图和调色板）→ Translate（规则结果）→ Think（Ollama）→ Draw（概念图）→ Build（Blender 通过 MCP 建模）→ Render（效果图和三视图）。
- 最后的 3D 窗口：拖动旋转，按钮有 *Play sound*、*Wind*（起风）、*Lights off*（关灯）、*Rotate*，以及下载 GLB 文件。

**Library（文件库）**

- 上方五张卡片：images、sounds、texts、sound drawings、objects，显示数量、文件夹和大小。点卡片切换。
- 三张总览图：图片总览、词频图、CLIP 地图。
- 可以按搜索词、声音家族、文本类型筛选。点一张图片会显示完整信息（作者、年代、材质、CLIP 标签、YOLOE 识别结果、颜色、来源链接）。点声音图可以播放声音。

每生成一个物件，它就自动加入文件库和搜索结果，数据集随着使用不断扩大。

---

## 五、加入 SAM 3D（可选）

1. 生成物件后，在右侧找到 Stable Diffusion 画的概念图（或在 `som_data/objects/<物件文件夹>/concept.png`）。
2. 放进你的 SAM 3D 软件生成 3D 模型，导出 `.glb`。
3. 按网页提示的名字保存，例如 `som_data/sam3d/snd_1-17367-A-10.glb`。
4. 对同一段声音再点一次 **Make**，SAM 3D 模型会被自动缩放，作为小装饰摆在展台上。

---

## 六、常见问题

- **1A 的 Selenium 没找到结果**：Met 网站的结构可能变了。程序会自动改用 API 补足，图片数量不受影响。表格里的 `found_by` 一栏会显示每张图是 selenium 还是 api 找到的。
- **第 3 节显示 Classifier ready: False**：YAMNet 模型没下载成功，检查网络后重新运行第 3 节第一个格子。
- **第 10 节 MCP 报错**：Blender 没打开，或 MCP 没在运行。
- **网站上 Build 显示 skipped**：同上，其他步骤不受影响。
- **Think 显示 by template**：Ollama 没打开。
- **渲染太慢或电脑太烫**：在 `config.py` 里把 `RENDER_SAMPLES` 改成 24。
- **Render 报错**：打开 `som_data/objects/<物件文件夹>/render_log.txt`，把最后几行发给我。

---

## 七、作业要求对照

| 作业要求 | 对应位置 |
|---|---|
| 2–3 个不同模态的数据集，用 ML 模型分析 | 图像（CLIP、YOLOE）、声音（MediaPipe）、文本（词频），notebook 第 1–4 节 |
| 界面里能做关键词搜索 | 网站左侧搜索框；notebook 第 4 节 CLIP 搜索 |
| 自己写的转译脚本，扩大数据集，切换模态 | 第 6A 节声音 → 图（新增 300 张画），第 6B 节声音 → 3D 物件；每次生成的物件加入数据集 |
| 通过 MCP 连接软件 | notebook 第 10 节和网站 Build 步骤（Blender MCP 的 `execute_blender_code`） |
| 安装 Ollama 并思考如何使用 | 第 8 节和网站 Think 步骤 |

**展示建议**：先打开网站的 Library 页，展示三个数据集和文件库；再回到 Machine，搜一个词（如 `rain`），点一段声音的 **Make**，边等边讲每一步用了什么模型、哪些是你自己的脚本；中途切到 Blender，展示物件是通过 MCP 建出来的；最后起风、关灯，展示三视图。

---

## 数据来源和许可

- 图片：The Metropolitan Museum of Art Open Access（公有领域）
- 声音：ESC-50（K. J. Piczak, 2015），CC BY-NC 3.0，仅限非商业用途
- 模型：MediaPipe YAMNet、OpenAI CLIP ViT-B/32、Ultralytics YOLOE、Ollama Llama 3.2、Stability AI SD-Turbo（非商业研究许可）
- 3D 预览：three.js（MIT）
