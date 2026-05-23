
forked from [https://github.com/corkborg/wd14-tagger-standalone](https://github.com/corkborg/wd14-tagger-standalone)

## preview

![](./img/SingleImage.png)
![](./img/ExcludeTags.png)
![](./img/Batch.png)

## install

```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## usage

1. Download the required ONNX model and CSV file to the model folder and rename(optional)

    Recommended [wd-eva02-large-tagger-v3](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3/tree/main)

```
- models
  - wd-eva02-large-tagger-v3.csv
  - wd-eva02-large-tagger-v3.onnx
```

```
python webui.py

or

.\RunWebUI.bat
```

## Using GPU

Requires CUDA 12.2 and cuDNN8.x.

```
pip install onnxruntime-gpu --extra-index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/pypi/simple/
```

https://onnxruntime.ai/docs/install/</br>
https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements

## Copyright

Public domain, except borrowed parts (e.g. `dbimutils.py`)
