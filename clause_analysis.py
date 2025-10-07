import os
import requests
import json
import logging
import re

logging.basicConfig(level=logging.INFO)


# -----------------------------
# Clean AI output for JSON parsing
# -----------------------------
def clean_json_string(s):
    """
    Remove unwanted formatting like triple backticks, extra text, etc.
    """
    if not s:
        return "{}"
    
    s = s.strip()
    
    # Remove markdown code blocks
    s = re.sub(r"^```json\s*", "", s, flags=re.MULTILINE | re.IGNORECASE)
    s = re.sub(r"^```\s*", "", s, flags=re.MULTILINE)
    s = re.sub(r"```\s*$", "", s, flags=re.MULTILINE)
    
    # Find JSON content (either {} or [])
    # Look for the first { or [ and last } or ]
    start_brace = s.find('{')
    start_bracket = s.find('[')
    
    # Determine which comes first
    if start_brace == -1 and start_bracket == -1:
        return "{}"
    elif start_brace == -1:
        start = start_bracket
        end = s.rfind(']')
    elif start_bracket == -1:
        start = start_brace
        end = s.rfind('}')
    else:
        start = min(start_brace, start_bracket)
        if start == start_brace:
            end = s.rfind('}')
        else:
            end = s.rfind(']')
    
    if start != -1 and end != -1 and end > start:
        s = s[start:end+1]
    
    return s.strip()


# -----------------------------
# AI Clause Analysis
# -----------------------------
def analyze_clauses(text):
    """
    Use AI to identify and classify important clauses in the contract.
    Returns a dictionary: {clause_type: clause_text}.
    """
    prompt = f"""
You are a highly skilled legal document assistant.

Identify and classify important clauses in the following contract.
Return ONLY valid JSON in the exact format:

{{
    "termination": "text of clause if found",
    "liability": "text of clause if found",
    "confidentiality": "text of clause if found",
    "payment": "text of clause if found",
    "force_majeure": "text of clause if found",
    "non_compete": "text of clause if found",
    "intellectual_property": "text of clause if found",
    "dispute_resolution": "text of clause if found",
    "warranty": "text of clause if found",
    "governing_law": "text of clause if found",
    "assignment": "text of clause if found",
    "amendment": "text of clause if found",
    "severability": "text of clause if found",
    "entire_agreement": "text of clause if found"
}}

If a clause is not present, return an empty string for that clause.

Contract text:
{text[:5000]}
"""

    logging.info("📌 Sending prompt to AI model for clause analysis...")
    result = call_ai_model(prompt)
    logging.info(f"📄 AI Raw Output:\n{result}")
    
    result = clean_json_string(result)
    logging.info(f"🧹 Cleaned Clause JSON:\n{result}")

    try:
        return json.loads(result)
    except Exception as e:
        logging.error(f"❌ JSON parse error in clause analysis: {e}")
        return {}


# -----------------------------
# AI Summary Generation
# -----------------------------
def generate_summary(text, entities, clauses):
    """
    Generate AI-powered contract summary.
    """
    prompt = f"""
You are a legal document assistant.

Analyze the following contract and generate a structured summary.

CONTRACT TEXT:
{text[:3000]}

Include:
1. CONTRACT TYPE
2. PARTIES INVOLVED
3. KEY TERMS & OBLIGATIONS
4. FINANCIAL TERMS
5. CONTRACT DURATION
6. CRITICAL CLAUSES
7. POTENTIAL RISKS

Use a concise, clear, professional style.
Limit summary to 500 words.
"""

    logging.info("📌 Sending prompt to AI model for summary generation...")
    result = call_ai_model(prompt)
    return result


# -----------------------------
# AI Model Helper
# -----------------------------
def call_ai_model(prompt):
    """
    Calls Groq API to process the given prompt.
    """
    try:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            logging.error("GROQ_API_KEY not set.")
            return "{}"

        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "model": "llama-3.3-70b-versatile",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 2000,
            "temperature": 0.2
        }

        logging.info("⚡ Sending request to Groq API...")
        response = requests.post(url, headers=headers, json=data, timeout=60)
        response.raise_for_status()

        content = response.json()['choices'][0]['message']['content']
        return content

    except Exception as e:
        logging.error(f"❌ AI clause analysis failed: {e}")
        return "{}"