# CMJRT — Cross-Modal Joint Representation Transformer

Local Streamlit research demo. Accepts an image and its caption; produces sentiment and sarcasm scores using frozen pretrained BERT and ViT encoders plus the selected trained CMJRT V1 or V2 classifier.

## 1. Export your own checkpoint from the existing Colab notebook

Run:
```python
import shutil
from google.colab import files
shutil.copyfile(SELECTED_CHECKPOINT, "/content/cmjrt_model.pth")
files.download("/content/cmjrt_model.pth")
```

Place the downloaded file in this project's models/ folder. The name must be cmjrt_model.pth. This package does not include any trained checkpoint or the pretrained weights.

## 2. Windows setup in VS Code

Open the extracted CMJRT-App folder, then open Terminal > New Terminal. Use a supported Python 3.11 or 3.12 installation.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the displayed local URL (usually http://localhost:8501).

The first analysis downloads the BERT and ViT models from Hugging Face. Internet access, adequate disk space and RAM are needed. CPU inference is supported, with GPU acceleration when PyTorch detects CUDA.

## 3. How to use

Upload an image, enter its caption, and press Analyze image and text. The program selects the correct architecture from the checkpoint's fusion layer width and loads its weights strictly. It reports all class scores and the highest-scoring class for each task.

## 4. Limitations and reproducibility

- Original project implementation: cross-modal attention and multitask heads, with optional skip fusion in V2. Not a verified replication of a paper named CMJRT.
- Dataset: Memotion, SemEval 2020 Task 8, https://aclanthology.org/2020.semeval-1.99/ and https://zenodo.org/records/3960165
- Encoders: google-bert/bert-base-uncased; google/vit-base-patch16-224.
- Text: 64 token positions. Sentiment: negative/neutral/positive. Sarcasm: non-sarcastic/sarcastic.
- Scores are uncalibrated; the model is a research prototype, not a reliable decision system. Report actual experiment metrics from the Colab notebook, including baselines and limitations. Do not claim a higher accuracy based on a demo.
- This source package includes both architectures but no trained parameters or dataset. Only use your own trusted checkpoint.
