import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "facebook/nllb-200-distilled-600M"

print("===== UJI NLLB =====")
print("Model:", MODEL_NAME)
print("GPU:", torch.cuda.get_device_name(0))

print("\nMemuat tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    src_lang="eng_Latn",
)

print("Memuat model...")

model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
).to("cuda").eval()

text_en = (
    "Glaucoma is a group of eye diseases "
    "that can damage the optic nerve "
    "and cause vision loss."
)

inputs = tokenizer(
    text_en,
    return_tensors="pt",
    truncation=True,
    max_length=512,
).to("cuda")

print("\nMenerjemahkan...")

with torch.inference_mode():
    output = model.generate(
        **inputs,
        forced_bos_token_id=tokenizer.convert_tokens_to_ids(
            "ind_Latn"
        ),
        max_new_tokens=128,
        num_beams=4,
        do_sample=False,
    )

text_id = tokenizer.decode(
    output[0],
    skip_special_tokens=True,
)

print("\n===== HASIL TERJEMAHAN =====")
print("Inggris:", text_en)
print("Indonesia:", text_id)

print("\n===== INFORMASI GPU =====")
print(
    "Peak VRAM:",
    round(
        torch.cuda.max_memory_allocated() / 1024**3,
        2,
    ),
    "GiB",
)

print("\nSTATUS: INFERENSI SELESAI")