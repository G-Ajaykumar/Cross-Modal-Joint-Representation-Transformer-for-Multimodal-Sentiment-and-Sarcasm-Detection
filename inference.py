"""Feature extraction and inference matching the Colab preprocessing."""
import torch
from transformers import AutoModel, AutoTokenizer, AutoImageProcessor
from model import load_checkpoint

TEXT_MODEL = "google-bert/bert-base-uncased"
IMAGE_MODEL = "google/vit-base-patch16-224"
SENTIMENT_LABELS = ("Negative", "Neutral", "Positive")
SARCASM_LABELS = ("Non-Sarcastic", "Sarcastic")


class Predictor:
    def __init__(self, checkpoint_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.version = load_checkpoint(checkpoint_path, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL)
        self.image_processor = AutoImageProcessor.from_pretrained(IMAGE_MODEL)
        self.text_encoder = AutoModel.from_pretrained(TEXT_MODEL).to(self.device).eval()
        self.image_encoder = AutoModel.from_pretrained(IMAGE_MODEL).to(self.device).eval()
        for encoder in (self.text_encoder, self.image_encoder):
            encoder.requires_grad_(False)

    @torch.inference_mode()
    def predict(self, caption, image):
        text = self.tokenizer(
            caption, padding="max_length", truncation=True,
            max_length=64, return_tensors="pt"
        ).to(self.device)
        visual = self.image_processor(
            images=image.convert("RGB"), return_tensors="pt"
        ).to(self.device)
        # Preserve the float16 feature-cache round trip used during training.
        t = self.text_encoder(**text).last_hidden_state.half().float()
        v = self.image_encoder(**visual).last_hidden_state.half().float()
        outputs = self.model(t, v, text["attention_mask"])
        scores = {}
        for name, labels in (
            ("sentiment", SENTIMENT_LABELS), ("sarcasm", SARCASM_LABELS)
        ):
            probabilities = torch.softmax(
                outputs[f"{name}_logits"], dim=1
            )[0].cpu().tolist()
            scores[name] = {
                label: float(value) for label, value in zip(labels, probabilities)
            }
        return scores
