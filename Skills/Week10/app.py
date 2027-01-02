
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

app = FastAPI(
    title="Experiment 10 - Three Transformer Families"
)

# Load models once when server starts
print("Loading models. Please wait...")

bert = pipeline(
    "fill-mask",
    model="bert-base-uncased"
)

gpt2 = pipeline(
    "text-generation",
    model="distilgpt2"
)

flan_tok = AutoTokenizer.from_pretrained(
    "google/flan-t5-small"
)

flan_model = AutoModelForSeq2SeqLM.from_pretrained(
    "google/flan-t5-small"
)

print("All models loaded successfully!")


# Five test questions
GOLDEN = [
    {
        "question": "Which data structure uses LIFO order?",
        "expected": "stack",
        "cloze": "The data structure that uses LIFO order is a [MASK].",
        "stem": "The data structure that uses LIFO order is a"
    },
    {
        "question": "Which data structure uses FIFO order?",
        "expected": "queue",
        "cloze": "The data structure that uses FIFO order is a [MASK].",
        "stem": "The data structure that uses FIFO order is a"
    },
    {
        "question": "Which search halves a sorted array at every step?",
        "expected": "binary",
        "cloze": "The search that halves a sorted array at every step is [MASK] search.",
        "stem": "The search that halves a sorted array at every step is called"
    },
    {
        "question": "Which graph traversal uses a queue?",
        "expected": "breadth",
        "cloze": "The graph traversal that uses a queue is [MASK]-first search.",
        "stem": "The graph traversal that uses a queue is called"
    },
    {
        "question": "A function that calls itself is called what?",
        "expected": "recursive",
        "cloze": "A function that calls itself is called a [MASK] function.",
        "stem": "A function that calls itself is called a"
    }
]


# Calculate execution time
def timed(fn, *args):
    start = time.time()
    output = fn(*args)
    milliseconds = round((time.time() - start) * 1000)
    return output, milliseconds


# BERT prediction
def run_bert(cloze):
    output = bert(cloze, top_k=3)

    return [
        {
            "token": item["token_str"].strip(),
            "p": round(item["score"], 3)
        }
        for item in output
    ]


# GPT-2 text generation
def run_gpt2(stem, max_new_tokens=25):
    output = gpt2(
        stem,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=gpt2.tokenizer.eos_token_id
    )[0]["generated_text"]

    return output[len(stem):].strip()


# Flan-T5 question answering
def run_flan(prompt, max_new_tokens=40):
    ids = flan_tok(
        prompt,
        return_tensors="pt"
    )

    output = flan_model.generate(
        **ids,
        max_new_tokens=max_new_tokens
    )

    return flan_tok.decode(
        output[0],
        skip_special_tokens=True
    )


# Input structure
class CompareIn(BaseModel):
    bert_text: str
    text: str
    context: str | None = None


# Homepage
@app.get("/")
def home():
    html_path = Path(__file__).parent / "index.html"
    return FileResponse(html_path)


# Compare three models
@app.post("/compare")
def compare(body: CompareIn):

    ctx = (body.context or "").strip()
    text = body.text.strip()

    bert_in = f"{ctx} {body.bert_text}".strip()

    if text.endswith("?"):
        gpt2_in = (
            f"Context: {ctx}\nQuestion: {text}\nAnswer:"
            if ctx else f"Question: {text}\nAnswer:"
        )

        flan_in = (
            f"Answer the question using the context. Give a concise answer.\n"
            f"Context: {ctx}\nQuestion: {text}"
            if ctx else f"Answer concisely: {text}"
        )

    else:
        gpt2_in = f"{ctx} {text}".strip()

        flan_in = (
            f"Context: {ctx}\n{text}"
            if ctx else text
        )

    result = {
        "inputs": {
            "bert": bert_in,
            "gpt2": gpt2_in,
            "flan": flan_in
        }
    }

    if "[MASK]" in bert_in:
        result["bert"], result["bert_ms"] = timed(
            run_bert, bert_in
        )
    else:
        result["bert"] = [
            {"token": "Add [MASK] to the BERT sentence", "p": 0}
        ]
        result["bert_ms"] = 0

    result["gpt2"], result["gpt2_ms"] = timed(
        run_gpt2, gpt2_in
    )

    result["flan"], result["flan_ms"] = timed(
        run_flan, flan_in
    )

    return result


# Five-question evaluation
@app.get("/golden")
def golden():

    rows = []
    score = {
        "bert": 0,
        "gpt2": 0,
        "flan": 0
    }

    for item in GOLDEN:

        b = run_bert(item["cloze"])[0]["token"]

        c = run_gpt2(item["stem"], 12)
        gp = c.split()[0].strip(".,") if c else ""

        f = run_flan(
            f"Answer the question in one word: {item['question']}",
            10
        ).split()

        f = f[0].strip(".,") if f else ""

        hits = {
            "bert": b.lower().startswith(item["expected"]),
            "gpt2": gp.lower().startswith(item["expected"]),
            "flan": f.lower().startswith(item["expected"])
        }

        for model in score:
            score[model] += hits[model]

        rows.append({
            "question": item["question"],
            "expected": item["expected"],
            "bert": b,
            "gpt2": gp,
            "flan": f,
            "hits": hits
        })

    return {
        "rows": rows,
        "score": score,
        "total": len(GOLDEN)
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
