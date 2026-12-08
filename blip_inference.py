
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForQuestionAnswering

model_name = "Salesforce/blip-vqa-base"

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

processor = BlipProcessor.from_pretrained(model_name)
model = BlipForQuestionAnswering.from_pretrained(model_name)
model.to(device)
model.eval()

print("Model loaded successfully!")

image = Image.open("test_image.jpg").convert("RGB")

def ask_question(image, question):
    inputs = processor(
        images=image,
        text=question,
        return_tensors="pt"
    ).to(device)

    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=30)

    answer = processor.decode(
        output[0],
        skip_special_tokens=True
    )

    return answer

questions = [
    "What animal is in the picture?",
    "What is behind the cats?",
    "What are the cats doing?",
    "How many cats are in the picture?"
]

results = []

for question in questions:
    answer = ask_question(image, question)

    results.append({
        "question": question,
        "answer": answer
    })

    print("Question:", question)
    print("Answer:", answer)
    print()
