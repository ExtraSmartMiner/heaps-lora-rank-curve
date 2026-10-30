"""
=====================================================================================================
model.py  --  BUILD THE NETWORK FOR EACH FINE-TUNING METHOD AND COUNT ITS TRAINABLE PARAMETERS
=====================================================================================================
THE NETWORK (same for every method)
    224x224 image
      -> cut into 196 patches of 16x16 px, each turned into a 768-dim vector (+ position embedding)
      -> a learnable [CLS] token is added in front -> 197 tokens
      -> 12 transformer blocks (self-attention + MLP), pretrained on ImageNet-21k
      -> final LayerNorm, take the [CLS] token's 768-dim output
      -> NEW linear classifier 768 -> 100 (randomly initialized; trained in every method)
      -> 100 scores (logits); softmax inside the cross-entropy loss turns them into probabilities

THE THREE METHODS (what is allowed to change during training)
    head : backbone frozen; only the classifier trains (a "linear probe").
           trainable = 768*100 + 100 = 76,900
    lora : backbone frozen; LoRA adapters on the query + value projections of all 12 blocks,
           plus the classifier, train.
           trainable = 76,900 + 36,864 * r       (e.g. r = 8 -> 371,812)
    full : every weight trains (full fine-tuning).
           trainable = 85,875,556

WHERE 36,864 * r COMES FROM
    LoRA on a 768x768 matrix adds A (r x 768) and B (768 x r) = 2 * 768 * r = 1,536 * r parameters.
    2 matrices per block (query, value) * 12 blocks = 24 matrices -> 24 * 1,536 * r = 36,864 * r.

LoRA ON ALL LINEAR LAYERS (targets = "all", only for the placement ablation)
    A layer with n_in inputs and n_out outputs gets A (r x n_in) and B (n_out x r) = r * (n_in + n_out).
      query, key, value, output: 768 -> 768, each  r * 1,536
      fc1: 768 -> 3072 and fc2: 3072 -> 768, each  r * 3,840
    per block: 4 * 1,536 r + 2 * 3,840 r = 13,824 r;  12 blocks -> 165,888 * r
    r = 8: 76,900 + 165,888 * 8 = 1,404,004 trainable  (close to q+v at r = 32: 1,256,548)
=====================================================================================================
"""
from peft import LoraConfig, get_peft_model
from transformers import ViTForImageClassification

import config


# =====================================================================================================
# 1. LOAD THE PRETRAINED ViT WITH A NEW 100-CLASS HEAD
# =====================================================================================================
def load_pretrained_vit():
    """Download (or load from cache) ViT-B/16 pretrained on ImageNet-21k, with a fresh 768 -> 100 classifier.

    The checkpoint has no 100-class classifier, so transformers creates a new one with random
    weights (it prints "classifier.weight | MISSING" - that is expected). The checkpoint also
    contains a "pooler" layer that this model class does not use ("pooler... | UNEXPECTED",
    also expected): the classifier reads the [CLS] token directly.
    """
    return ViTForImageClassification.from_pretrained(
        config.MODEL_NAME,
        revision=config.MODEL_REVISION,   # pinned version of the weights
        num_labels=config.NUM_CLASSES,    # size of the new classifier's output
    )


# =====================================================================================================
# 2. BUILD THE MODEL FOR ONE METHOD
# =====================================================================================================
def build_model(method, rank=None, targets=config.DEFAULT_LORA_TARGETS):
    """Return the model for `method` ("head", "lora" or "full"), with the right weights frozen.

    `targets` (LoRA only) names a set of layers in config.LORA_TARGET_SETS: "qv" or "all".

    "Frozen" = requires_grad is False: no gradient is computed for that weight and the optimizer
    never changes it.
    """
    model = load_pretrained_vit()

    # ---- Full fine-tuning: leave every weight trainable ------------------------------------------
    if method == "full":
        return model

    # ---- Head-only (linear probe): freeze everything except the classifier -----------------------
    if method == "head":
        for name, param in model.named_parameters():
            # Parameter names look like "vit.layers.3.attention.q_proj.weight" or "classifier.weight".
            param.requires_grad = name.startswith("classifier")
        return model

    # ---- LoRA: freeze the backbone, add trainable low-rank adapters ------------------------------
    if method == "lora":
        lora_config = LoraConfig(
            r=rank,                                # rank of the update B A (the variable we sweep)
            lora_alpha=config.LORA_ALPHA,          # the update is scaled by alpha / r
            target_modules=config.LORA_TARGET_SETS[targets],   # which layers get adapters
            lora_dropout=config.LORA_DROPOUT,
            bias="none",                           # biases stay frozen
            modules_to_save=["classifier"],        # the new classifier must also train (it starts random)
        )
        # get_peft_model (from the PEFT library) does three things:
        #   1. freezes every original weight of the model,
        #   2. wraps each target layer (e.g. q_proj, v_proj) so its output becomes  W0 x + (alpha / r) * B(A(x)),
        #      with A initialized randomly (Kaiming-uniform) and B initialized to ZERO, so that
        #      B A = 0 and the model starts out computing exactly what the pretrained model computes,
        #   3. keeps a trainable copy of the classifier (modules_to_save).
        return get_peft_model(model, lora_config)

    raise ValueError(f"unknown method: {method!r} (expected 'head', 'lora' or 'full')")


# =====================================================================================================
# 3. COUNT PARAMETERS
# =====================================================================================================
def count_parameters(model):
    """Return (trainable, total) parameter counts. Trainable = the ones the optimizer updates."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
