# 图像转SVG模型的噪声鲁棒性研究

在同一张图上改变噪声类型和强度，比较生成的SVG与干净参考图的差异。项目提供StarVector 1B和OmniSVG 4B的推理入口，以及中值滤波和颜色量化两种预处理方法。

## 当前进度

已从StarVector的9张示例图生成243张输入，其中9张为干净图，234张为退化图。两种预处理各生成243张。仓库中的两个CSV记录了样本名、配对关系或处理方式及文件哈希。尚未完成模型推理和指标对比，当前数据仅用于小规模实验。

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

## 结果解读

每组输出位于`predictions/<模型>/<方法>/`。逐图查看`scores.csv`中的状态，再用`summary.csv`按退化类型和强度比较可渲染率及各项均值。可渲染率以该组全部输入为分母，其余均值仅使用有效输出。

MSE、PSNR、SSIM以干净原图为参考。路径数、路径点数、渐变数和文件字节数描述SVG复杂度。填充色误差是近似指标。比较预处理效果时应同时检查干净图上的细节损失和失败样本，避免仅凭成功样本的平均分下结论。
