# 图像转SVG模型的噪声鲁棒性研究

在同一张图上改变噪声类型和强度，比较生成的SVG与干净参考图的差异。项目提供StarVector 1B和OmniSVG 4B的推理入口，以及中值滤波和颜色量化两种预处理方法。

## 当前进度

已从StarVector的9张示例图生成243张输入，其中9张为干净图，234张为退化图。两种预处理各生成243张。已完成VTracer传统矢量化对照实验。StarVector和OmniSVG的神经模型推理仍待完成。

## VTracer对照实验

使用VTracer 1.1.0默认参数和resvg白底渲染，三组各243张均可渲染。以下只统计234张退化图，按输入等权平均，参考图均为对应干净原图。

|预处理|平均SSIM|平均路径数|相对原始输入SSIM提高的张数|
|---|---:|---:|---:|
|无|0.90977|43.4|—|
|3×3中值滤波|0.90734|41.3|96|
|16色量化|0.91075|31.1|136|

量化后平均路径数减少约28%，平均SSIM变化较小。JPEG组的平均路径数从89.3降至51.7，而局部颜色扰动组的SSIM从0.93896降至0.92807。9张原图的多种退化版本存在相关性，结果仅描述这批样本。详见[配对比较](results/vtracer/comparison.csv)及[各强度统计](results/vtracer/)。

CPU复现只需下文的StarVector源码示例图和以下命令。使用同一渲染器比较时，给evaluate.py传入 `--renderer resvg`。

```bash
python -m pip install numpy pillow scikit-image vtracer==1.1.0 resvg-py==0.6.0
python build_dataset.py
python build_preprocessing.py
python run_vtracer.py
python summarize_vtracer.py
```

## 复现实验

在Linux或WSL的项目根目录运行。需要Git、Conda、NVIDIA GPU、C++编译器和Cairo运行库。首次安装及加载模型需要联网。安装脚本会创建或复用starvector环境，编译FlashAttention可能耗时较长。

```bash
git clone https://github.com/joanrod/star-vector.git upstream/star-vector
git -C upstream/star-vector checkout 0e083c1911760aa31bc576ca7f337a7f8ee605ec
bash setup_starvector.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate starvector
python build_dataset.py
python build_preprocessing.py
```

输入统一为224×224白底RGB图。JPEG、WebP、模糊、降采样后放大、锐化、亮度、饱和度、颜色偏移、局部颜色扰动各设三级。低彩色像素占比的图片跳过饱和度变化。重建数据会更新清单，图像编码库版本可能影响哈希。

```bash
for method in baseline median quantize; do
  python infer.py starvector --method "$method" || break
  python evaluate.py "predictions/starvector/$method" || break
done
```

首次推理会从Hugging Face加载[StarVector 1B](https://huggingface.co/starvector/starvector-1b-im2svg)及模型代码。重复运行会覆盖同名预测文件。

OmniSVG使用独立环境。将[OmniSVG](https://github.com/OmniSVG/OmniSVG)克隆到`upstream/OmniSVG`，切换到`308b49b3e3df29c8b5424bbaa7f1f7c6ff218e8d`，按上游说明安装依赖及权重。将推理命令和评估路径中的`starvector`换成`omnisvg`。两个模型的运行结果均待验证。

## StarVector 1B离线运行

将[完整权重和分词器](https://huggingface.co/starvector/starvector-1b-im2svg/tree/380ab95d25a8e9ab1dc825debe238b4953ae13b9)下载到项目根目录的 `models/starvector-1b-im2svg/`，确保两个safetensors分片、权重索引、配置、词表和合并规则都在该目录。模型文件不随仓库分发。

可在项目根目录运行 `(cd models/starvector-1b-im2svg && sha256sum -c ../../starvector.sha256)` 校验14个文件。安装依赖并生成输入后，运行 `bash run_starvector.sh`。脚本激活starvector环境，逐组跳过已有的非空预测文件，使用resvg评估。更换权重或生成参数后应使用新的输出目录，避免混用已有结果。

离线入口使用上游CLIP视觉编码器、适配器和Transformers的GPTBigCode，依据1B配置创建网络，严格匹配完整权重，输入嵌入和输出层共享参数。使用FP16进行CUDA推理，CPU使用FP32。该加载方式与在线入口的逐项数值一致性尚未验证。

## 结果解读

每组输出位于`predictions/<模型>/<方法>/`。逐图查看`scores.csv`中的状态，再用`summary.csv`按退化类型和强度比较可渲染率及各项均值。可渲染率以该组全部输入为分母，其余均值仅使用有效输出。

MSE、PSNR、SSIM以干净原图为参考。路径数、路径点数、渐变数和文件字节数描述SVG复杂度。填充色误差是近似指标。比较预处理效果时应同时检查干净图上的细节损失和失败样本，避免仅凭成功样本的平均分下结论。
