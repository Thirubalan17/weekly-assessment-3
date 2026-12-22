from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI(title="Ticket Classifier API")

## Loading the saved fine-tuned model ONCE at startup
classifier = pipeline(
    "text-classification",
    model="./saved_ticket_model",
    tokenizer="./saved_ticket_model",
)


class TicketRequest(BaseModel):
  text: str


@app.post("/predict")
def predict(request: TicketRequest):
  ## Return 422 Unprocessable Entity if text is empty or whitespace only
  if not request.text or not request.text.strip():
    raise HTTPException(status_code=422, detail="Text must not be empty.")

  result = classifier(request.text)[0]
  return {
      "label": result["label"],
      "confidence": round(float(result["score"]), 4),
  }


