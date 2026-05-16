# fastapi
from fastapi import FastAPI, Request
from pydantic import BaseModel
from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch
import re
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles



#initalizes our fastapi app

app=FastAPI(title="T5 Text Summarization API",description="An API for text summarization using the T5 model",version="1.0")

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Load the T5 model and tokenizer
model=T5ForConditionalGeneration.from_pretrained("./saved_summary_model")
tokenizer=T5Tokenizer.from_pretrained("./saved_summary_model")

#device
import torch
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device=torch.device("cuda")
else:
    device=torch.device("cpu")
print("device : ",device)
model.to(device)

#templates
templates = Jinja2Templates(directory="templates")

#input schema for dialogue => string
class DialogueInput(BaseModel):
    dialogue:str

def clean_data(text):
    text=re.sub(r"\r\n"," ",text)
    text=re.sub(r"\n"," ",text)
    text=re.sub(r"\s+"," ",text)
    text=text.strip().lower()
    return text

def summarize_dialogue(dialogue:str) -> str:
    dialogue=clean_data(dialogue)

    #tokenize 

    inputs=tokenizer( 
        dialogue,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt"
    )
    # inputs ko GPU par bhejo
    inputs = {k: v.to(device) for k, v in inputs.items()}
    #generate the summary
    model.to(device)
    targets=model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=150,
        num_beams=4,
        early_stopping=True
    )
    #token => word

    summary= tokenizer.decode(targets[0],skip_special_tokens=True)
    return summary

#api endpoint
@app.post("/summarize/",)
async def summarize(dialogue_input:DialogueInput):
    summary = summarize_dialogue(dialogue_input.dialogue)
    return {"summary": summary}

@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request}
    )