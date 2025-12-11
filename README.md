# SCI Plot Tool 使用说明

## 工具简介
- 基于 PyQt6 的可视化排版工具，可批量加载多个模型的 CT/图像结果并以网格方式展示。
- 支持灰度/彩色图、窗口化调节、ROI 放大、箭头标注与热力图差异对比。
- 采用模块化结构：`plot_tools` 包含主窗口、控件、图像面板以及工具函数，`main.py` 负责启动应用。

## 运行环境
- Python 3.9+（建议 64 位）  
- 依赖：`PyQt6`, `numpy`, `Pillow`

### 启动命令
```bash
pip install PyQt6 numpy pillow
python main.py
```

## 界面组成
- **Data & Match（Tab 1）**
  - Root Dir：选择包含多个模型结果的根目录，每个模型位于一级子目录。
  - Template：选择一张模板图片，用于自动匹配各模型中的同名文件。
  - Manual：左侧 GT/Baseline 控件可手动指定参考图像和数据格式（Pixel / μ）。
  - 列表：各模型行可启用/禁用展示、选择文件与数据格式。
- **Settings & Tools（Tab 2）**
  - View Mode / Heatmap：Corner 模式展示角落放大，Bottom 模式在下方放置一到两个 ROI；可选热力图对比（需加载 GT）。
  - ROI Manager：集中增删 ROI、设置放大角、箭头颜色与清空操作。
  - Grid & Spacing：控制排版行列数、水平/垂直间距及文字样式。
  - Windowing：灰度模式下的最小 HU、最大 HU 与窗宽窗位参数。
  - Interaction：Swap Mode 支持拖拽互换排序，Draw ROI 按钮进入 ROI 绘制。
  - Export：右下角按钮可保存排版 PNG（可选透明背景）并生成 JSON 元数据。

## 基本操作流程
1. **选择根目录**  
   点击 “Select Root Dir”，工具会扫描该目录下的所有子文件夹作为模型列表。
2. **指定模板/子路径**  
   - 可直接填写 Sample Subpath（相对模型目录），或通过 “Select Template” 选取根目录内的图像，系统将自动解析子路径与文件名。
3. **配置文件与格式**  
   - 对 GT/Baseline 控件可手动浏览文件，布尔开关用于控制是否参与绘制。  
   - 各模型行的复选框控制是否在画布中显示；ComboBox 选择具体文件、数据格式（像素 or μ）。
4. **生成画布**  
   点击 “Generate Canvas”：会加载所有勾选文件、初始化 ROI 管理器、自动估算网格尺寸并刷新显示。
5. **窗口化与显示风格**  
   - 调整 Windowing 区域参数后会实时刷新所有面板。  
   - Corner/Bottom 模式与字体颜色可在 Settings 里切换。
6. **ROI 管理**  
   - 开启 “Add ROI” 后在任意面板拖拽绘制 ROI，系统会自动分配颜色、默认放大角。  
   - ROI 表格可修改放大角（TL/TR/BL/BR）、颜色、箭头颜色，或启动 Arrow Draw 在放大区域内绘制箭头。  
   - 清除、删除按钮可快速维护 ROI 列表，所有面板实时同步。
7. **排序与画布布局**  
   - 进入 Swap Mode 后拖拽面板即可互换顺序；行列数与间距可在 Grid 设置中微调。
8. **保存结果**  
   - “Save Final Image” 会按照当前网格、间距、窗宽窗位导出高分辨率 PNG。  
   - 同名 JSON 包含根目录、模板信息、窗宽窗位、布局行列与间距、透明背景标记，便于复现。

## 热力图模式
- 勾选 “Show Diff Heatmap” 且加载 GT 后，底部模式可展示 ROI 的差异热力图。  
- 若同时提供 Baseline，系统会计算全局最大差值作为归一化标准，提升不同模型之间的可比性。

## 项目结构
```
plot_tools/
├── app.py                 # QApplication 入口
├── models/roi.py          # ROI 数据结构
├── utils/
│   ├── image_utils.py     # 图像加载与窗口化
│   └── math_utils.py      # HU/μ、伪彩映射等函数
├── widgets/
│   ├── controls.py        # Root/Manual/模型列表相关控件
│   └── image_panel.py     # 可拖拽图像面板
└── windows/
    └── main_window.py     # 主窗口与业务逻辑
main.py                    # 程序入口，导入并启动 app.main
```

## 常见问题
- **无法加载文件**：确认根目录结构为 `root/<model>/<subpath>/<files>`，并确保格式在支持列表（png/jpg/tiff/npy）。
- **热力图提示 Missing GT**：需要在 GT 控件中勾选并指定 GT 文件后才能启用。
- **保存透明背景**：在 Settings 页面勾选 “Transparent Background” 后导出，PNG 会保留透明像素。

如需进一步定制（例如新增文件格式、批量导出脚本等），可在 `plot_tools` 包内对应模块扩展逻辑。软件按照模块化方式拆分，便于重用与单元测试。
