
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForQuestionAnswering

model_name = "Salesforce/blip-vqa-base"

print("Loading processor and model from Hugging Face...")

processor = BlipProcessor.from_pretrained(model_name)
model = BlipForQuestionAnswering.from_pretrained(model_name)
model.eval()

print("Model loaded successfully!")






image = Image.open("test_image.jpg").convert("RGB")
def ask_question(image, question):
    inputs = processor(
        image,
        question,
        return_tensors="pt"
    )

    output = model.generate(**inputs)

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

for question in questions:
    answer = ask_question(image, question)
    print("Question:", question)
    print("Answer:", answer)
    print()

