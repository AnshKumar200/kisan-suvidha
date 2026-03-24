import os
import json
import torch
import pandas as pd
from flask import Flask, request, jsonify
from transformers import T5ForConditionalGeneration, T5TokenizerFast

app = Flask(__name__)

MODEL_PATH = os.environ.get("MODEL_PATH", "./kisan_suvidha_model_final")
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Loading model from {MODEL_PATH} on {DEVICE}...")
tokenizer = T5TokenizerFast.from_pretrained(MODEL_PATH)
model     = T5ForConditionalGeneration.from_pretrained(MODEL_PATH).to(DEVICE)
model.eval()
print("Model ready.")

def generate_answer(question, max_new_tokens=256, num_beams=4):
    input_text = f"question: {question}"
    inputs = tokenizer(
        input_text, return_tensors="pt",
        max_length=256, truncation=True
    ).to(DEVICE)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            early_stopping=True,
            no_repeat_ngram_size=3
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": MODEL_PATH}), 200

@app.route("/chat", methods=["POST"])
def chat():
    """
    Expected JSON body:
    {
        "message"        : "farmer query string",
        "farmer_profile" : {"amount": 75000, "district": "Bhopal", "state": "Madhya Pradesh"},
        "conversation_id": "uuid"
    }
    Returns:
    {
        "answer"              : "text response",
        "lender_suggestions"  : [ {...}, {...} ]  // empty list if not a suggestion query
    }
    """
    data = request.get_json(force=True)
    if not data or "message" not in data:
        return jsonify({"error": "Missing required field: message"}), 400

    farmer_message = data["message"]
    farmer_profile = data.get("farmer_profile", {})

    answer = generate_answer(farmer_message)

    lender_suggestions = []

    return jsonify({
        "answer"            : answer,
        "lender_suggestions": lender_suggestions
    }), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    app.run(host="0.0.0.0", port=port)
