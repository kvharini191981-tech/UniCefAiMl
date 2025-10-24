import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
import re
import json
from flask import Flask, request, render_template

# ---- Flask App Setup ----
app = Flask(__name__)

# ---- Model and Tokenizer Config ----
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
print("Loading tokenizer and model...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        trust_remote_code=True
    ).to(device)

    print(f"Model loaded on {device}!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    tokenizer = None
    device = None

# ---- Query Parser ----
def parse_user_query(query, tokenizer, model, device):
    """
    Parses a natural language query into a structured JSON format using a language model.
    """
    if not model or not tokenizer:
        raise RuntimeError("Model or tokenizer is not loaded.")

    print(f"Parsing query: {query}")
    prompt = f"""
You are a helpful assistant that converts user queries about UNICEF literacy data into a structured JSON format.

User query: "Top 5 countries with the highest literacy rate."
JSON output: {{"metrics": ["literacy_rate"], "comparison": [{{"metric": "literacy_rate", "order": "desc"}}], "limit": 5}}

User query: "Lowest literacy rate countries."
JSON output: {{"metrics": ["literacy_rate"], "comparison": [{{"metric": "literacy_rate", "order": "asc"}}], "limit": 5}}

User query: "{query}"
JSON output: """

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        model.config.pad_token_id = tokenizer.eos_token_id
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        temperature=0.3,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )
    decoded_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Model output: {decoded_output}")   
    generated_text_start_index = decoded_output.rfind("JSON output:")
    if generated_text_start_index == -1:
        raise ValueError("Could not find the start of the JSON output in model response.")
    
    generated_text = decoded_output[generated_text_start_index + len("JSON output:"):].strip()
    json_matches = re.findall(r"\{.*\}", generated_text, re.DOTALL)
    if not json_matches:
        raise ValueError("No JSON found in the generated model output.")

    json_str = json_matches[-1].split('\n')[0].strip()
    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON: {e}")
        print(f"Problematic JSON string: '{json_str}'")
        raise ValueError("JSON decode failed due to malformed output.") from e

# ---- Data Processing Logic ----
def process_query(intent):
    print(f"Processing intent: {intent}")
    metrics = intent.get("metrics", [])
    comparisons = intent.get("comparison", [])
    limit = intent.get("limit", 5)

    if "literacy_rate" in metrics:
        try:
            df = pd.read_excel("UNICEF - Reports.xlsx", sheet_name="Youth Literacy Data")
            
            # Using the correct column names from the provided Excel sheet
            df = df[["REF_AREA", "PercentYouthWithLiteracy"]].dropna()
            
            # Determine the sort order from the intent or default to descending
            order = comparisons[0]["order"] if comparisons else "desc"
            ascending = (order == "asc")

            # Sort the DataFrame and convert to a list of dictionaries for the template
            df = df.sort_values(by="PercentYouthWithLiteracy", ascending=ascending)
            result_df = df.head(limit)
            
            # This is the key step: convert the DataFrame to a list of dictionaries
            # This format is easy for the HTML template to iterate over
            return result_df.to_dict('records')
        
        except FileNotFoundError:
            return [{"Error": "UNICEF - Reports.xlsx not found."}]
        except KeyError:
            return [{"Error": "Required columns not found in the Excel sheet."}]

    return [{"Error": "Only literacy_rate metric is supported in this version."}]

# ---- Flask Routes ----
@app.route("/", methods=["GET", "POST"])
def index():
    query_text = None
    query_result = None
    error_message = None

    if request.method == "POST":
        query_text = request.form.get("query")
        if query_text:
            try:
                # 1. Parse the query with the model
                parsed_json = parse_user_query(query_text, tokenizer, model, device)
                
                # 2. Process the parsed JSON to get data from the Excel file
                query_result = process_query(parsed_json)

                # Check for an error message in the result
                if query_result and "Error" in query_result[0]:
                    error_message = query_result[0]["Error"]
                    query_result = None

            except Exception as e:
                error_message = str(e)
                print(f"Error: {error_message}")
    
    return render_template("index.html", query=query_text, result=query_result, error=error_message)

if __name__ == "__main__":
    # Use Flask's built-in reloader for development
    app.run(debug=True)