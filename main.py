from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from transformers import pipeline
import numpy as np
print("✅ NumPy version:", np.__version__)
print("✅ NumPy test array:", np.array([1, 2, 3]))


app = FastAPI()

# Initialize the Hugging Face question-answering pipeline
qa_model = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")

# Load your dataset
literacy_data = pd.read_excel("UNICEF - Reports.xlsx", sheet_name="Youth Literacy Data")

class Query(BaseModel):
    query: str

@app.post("/ask")
def ask_question(query: Query):
    question = query.query.lower()

    # Check if the question pertains to literacy rates
    if "literacy rate" in question and "highest" in question:
        max_row = literacy_data.loc[literacy_data["PercentYouthWithLiteracy"].idxmax()]
        context = f"The highest youth literacy rate is {max_row['PercentYouthWithLiteracy']}% in {max_row['REF_AREA:Geographic area']}."
        print("✅ Context for QA model:", context)
        answer = qa_model(question=query.query, context=context)
        print("✅ Answer from QA model:", answer["answer"])
        return {"answer": answer["answer"]}

    return {"answer": "Sorry, I couldn't understand the question."}