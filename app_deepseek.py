from flask import Flask, request, render_template
import pandas as pd
import requests
import json
import re
import os

# ---- Setup ----
app = Flask(__name__)
DEEPSEEK_API_KEY = "sk-5a2652c30acd420b8b5363898f9de9f8"

# ---- DeepSeek API Call ----
import json
import requests

def parse_user_query(query):
    print(f"[LOG] Received user query: {query}")
    
    prompt = f"""
You are a helpful assistant that converts user queries about UNICEF literacy data into a structured JSON format.
Respond ONLY with JSON and nothing else.

User query: "Top 5 countries with the highest literacy rate."
JSON output: {{"metrics": ["literacy_rate"], "comparison": [{{"metric": "literacy_rate", "order": "desc"}}], "limit": 5}}

User query: "Lowest literacy rate countries."
JSON output: {{"metrics": ["literacy_rate"], "comparison": [{{"metric": "literacy_rate", "order": "asc"}}], "limit": 5}}

User query: "{query}"
JSON output:
"""

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}"
    }

    payload = {
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": "You convert user queries into structured JSON."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.3,
        "max_tokens": 200,
    }

    print("[LOG] Sending request to DeepSeek API...")
    response = requests.post("https://api.deepseek.com/v1/chat/completions", headers=headers, json=payload)

    print(f"[LOG] DeepSeek response status: {response.status_code}")
    if response.status_code != 200:
        raise RuntimeError(f"DeepSeek API Error: {response.status_code} - {response.text}")

    # Get the response content
    message = response.json()['choices'][0]['message']['content']
    print("[LOG] Raw model output:\n", message)

    # Try to find the first JSON object in the output
    try:
        # Find where the JSON starts
        json_start = message.find('{')
        if json_start == -1:
            raise ValueError("No JSON object found in model response.")

        json_str = message[json_start:].strip()
        print("[LOG] Extracted JSON string:\n", json_str)

        # Attempt to parse the JSON
        parsed = json.loads(json_str)
        print("[LOG] Parsed JSON:", parsed)
        return parsed

    except json.JSONDecodeError as e:
        print(f"[ERROR] JSON decode error: {e}")
        print(f"[ERROR] Problematic string: {json_str}")
        raise ValueError("JSON decode failed.") from e


# ---- Data Processing ----
def process_query(intent):
    print("[LOG] Processing parsed query:", intent)
    
    metrics = intent.get("metrics", [])
    comparisons = intent.get("comparison", [])
    limit = intent.get("limit", 5)

    if "literacy_rate" in metrics:
        try:
            print("[LOG] Reading Excel file...")
            df = pd.read_excel("UNICEF - Reports.xlsx", sheet_name="Youth Literacy Data")
            print("[LOG] Excel data loaded. Shape:", df.shape)
            print("Loaded literacy data. Columns:", df.columns)

            df = df[["REF_AREA:Geographic area", "PercentYouthWithLiteracy"]].dropna()
            print("[LOG] Cleaned data. Shape:", df.shape)

            order = comparisons[0]["order"] if comparisons else "desc"
            ascending = order == "asc"
            print(f"[LOG] Sorting by literacy rate ({'ascending' if ascending else 'descending'})...")

            result_df = df.sort_values(by="PercentYouthWithLiteracy", ascending=ascending).head(limit)
            print("[LOG] Final result:\n", result_df)

            return result_df.to_dict(orient="records")
        except FileNotFoundError:
            print("[ERROR] Excel file not found.")
            return [{"Error": "UNICEF - Reports.xlsx not found."}]
        except KeyError as e:
            print(f"[ERROR] Missing expected columns: {e}")
            return [{"Error": "Required columns not found in Excel."}]
        except Exception as e:
            print(f"[ERROR] Unexpected error: {e}")
            return [{"Error": str(e)}]

    print("[ERROR] Unsupported metric.")
    return [{"Error": "Unsupported metric requested."}]

# ---- Routes ----
@app.route("/", methods=["GET", "POST"])
def index():
    print("[LOG] Entered route /")
    query_text = None
    query_result = None
    error_message = None

    if request.method == "POST":
        query_text = request.form.get("query")
        print("[LOG] Received Query text: {}".format(query_text))
        print(f"[LOG] POST query: {query_text}")
        if query_text:
            try:
                parsed_json = parse_user_query(query_text)
                query_result = process_query(parsed_json)
                if query_result and "Error" in query_result[0]:
                    error_message = query_result[0]["Error"]
                    query_result = None
            except Exception as e:
                error_message = str(e)
                print(f"[ERROR] Exception occurred: {error_message}")

    print("[LOG] Rendering template with result:", query_result)
    return render_template("indexDeepSeek.html", query=query_text, result=query_result, error=error_message)

# ---- Run App ----
if __name__ == "__main__":
    print("[LOG] Starting Flask app...")
    app.run(debug=True)
