"""CMJRT V1/V2: compatible with the architecture trained in the Colab notebook."""
import torch
from torch import nn


class CrossModalBlock(nn.Module):
    def __init__(self, hidden_dim=256, num_heads=4):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=0.1,
            batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )

    def forward(self, query, context, context_mask=None):
        output, _ = self.attention(
            query=query, key=context, value=context,
            key_padding_mask=context_mask, need_weights=False
        )
        x = self.norm1(query + output)
        return self.norm2(x + self.ffn(x))


class CMJRT(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=256):
        super().__init__()
        self.text_projection = nn.Linear(input_dim, hidden_dim)
        self.image_projection = nn.Linear(input_dim, hidden_dim)
        self.text_to_image = CrossModalBlock(hidden_dim)
        self.image_to_text = CrossModalBlock(hidden_dim)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(0.2)
        )
        self.sentiment_classifier = nn.Linear(hidden_dim, 3)
        self.sarcasm_classifier = nn.Linear(hidden_dim, 2)

    def forward(self, text_features, image_features, text_mask):
        text = self.text_projection(text_features)
        image = self.image_projection(image_features)
        text_attended = self.text_to_image(text, image)
        image_attended = self.image_to_text(
            image, text, context_mask=~text_mask.bool()
        )
        mask = text_mask.unsqueeze(-1).to(text.dtype)
        text_pooled = (text_attended * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        image_pooled = image_attended.mean(dim=1)
        joint = self.fusion(torch.cat([text_pooled, image_pooled], dim=1))
        return {
            "sentiment_logits": self.sentiment_classifier(joint),
            "sarcasm_logits": self.sarcasm_classifier(joint),
            "joint_features": joint
        }


class CMJRTv2(CMJRT):
    def __init__(self, input_dim=768, hidden_dim=256):
        super().__init__(input_dim, hidden_dim)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(0.2)
        )

    def forward(self, text_features, image_features, text_mask):
        text = self.text_projection(text_features)
        image = self.image_projection(image_features)
        mask = text_mask.unsqueeze(-1).to(text.dtype)
        text_original = (text * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        image_original = image.mean(dim=1)
        text_attended = self.text_to_image(text, image)
        image_attended = self.image_to_text(
            image, text, context_mask=~text_mask.bool()
        )
        text_cross = (text_attended * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        image_cross = image_attended.mean(dim=1)
        joint = self.fusion(torch.cat(
            [text_original, image_original, text_cross, image_cross], dim=1
        ))
        return {
            "sentiment_logits": self.sentiment_classifier(joint),
            "sarcasm_logits": self.sarcasm_classifier(joint),
            "joint_features": joint
        }


def load_checkpoint(path, device):
    # Only load your own trusted exported checkpoint. Never deserialize arbitrary files.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["model_state_dict"]
    width = state["fusion.0.weight"].shape[1]
    if width == 512:
        model, version = CMJRT(), "CMJRT V1"
    elif width == 1024:
        model, version = CMJRTv2(), "CMJRT V2"
    else:
        raise ValueError(f"Unrecognized fusion width: {width}")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), version
