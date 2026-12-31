
# CMJRT — Cross-Modal Joint Representation Transformer

## Multimodal Sentiment and Sarcasm Detection

A multimodal deep learning research project that analyzes images and accompanying text to predict sentiment and sarcasm using Transformer-based architectures.

## Features

- BERT-based text feature extraction
- Vision Transformer (ViT) image feature extraction
- Bidirectional cross-modal attention
- Joint feature representation
- Multi-task learning
- Sentiment and sarcasm classification
- Interactive Streamlit application
- CPU and GPU inference support

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- BERT
- Vision Transformer
- Scikit-learn
- Pandas and NumPy
- Streamlit
- Google Colab
- VS Code

## Dataset

The project uses the Memotion dataset from SemEval 2020 Task 8.

- Original samples: 6,992
- Input modalities: Text and images
- Sentiment classes: Negative, Neutral, Positive
- Sarcasm classes: Sarcastic, Non-Sarcastic

[Research Paper](https://aclanthology.org/2020.semeval-1.99/)

[Dataset](https://zenodo.org/records/3960165)

## Model Architecture

Text and image features are extracted using pretrained BERT and ViT encoders. Bidirectional cross-modal attention combines both modalities into a joint representation, which is passed to separate sentiment and sarcasm classification heads.

Two architectures were developed:

- CMJRT V1 — Cross-modal attention with joint feature fusion.
- CMJRT V2 — Cross-modal attention with additional skip feature fusion.

CMJRT V2 contains 1,712,133 trainable parameters and was selected over V1 based on validation macro F1 performance.

## Experimental Results

Initial CMJRT V1 held-out test results:

| Metric | Score |
|---|---:|
| Sentiment Accuracy | 47.78% |
| Sentiment Macro F1 | 36.19% |
| Sarcasm Accuracy | 57.53% |
| Sarcasm Macro F1 | 51.66% |

Additional validation experiments compared text-only, image-only, simple fusion, CMJRT V1 and CMJRT V2 architectures.

V2 requires independent test evaluation before claiming an unbiased final performance improvement.

## Application Screenshots

### Screenshot 1

![CMJRT Application](screenshots/Screenshot%202026-12-31%20143715.png)

### Screenshot 2

![CMJRT Demonstration](screenshots/Screenshot%202026-12-31%20144108.png)

### Screenshot 3

![CMJRT Results](screenshots/Screenshot%202026-12-31%20144209.png)

## Installation

Create a Python virtual environment:

```powershell
python -m venv .venv
```

Install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Use the provided training notebook in Google Colab to train and export the selected checkpoint as `cmjrt_model.pth`.

Place it inside the `models` folder.

## Run the Application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

The pretrained BERT and ViT weights are downloaded during the first analysis.

## Limitations

- The model is a research prototype.
- Class imbalance and differences between memes and real-world photographs can affect prediction quality.
- Softmax prediction scores are not calibrated confidence estimates.
- Trained checkpoints and the original dataset are not included in this repository.
- This project is an original implementation rather than a verified reproduction of a published CMJRT paper.

## Author

Ajay Kumar

AI and Machine Learning Project
