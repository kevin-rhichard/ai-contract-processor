import os
import requests
import json
import re
import PyPDF2
import docx
import logging

logging.basicConfig(level=logging.INFO)

# -----------------------------
# Text Extraction Functions
# -----------------------------
def extract_text(filepath):
    """Extract text from PDF, DOCX, or TXT files"""
    ext = filepath.lower().split('.')[-1]
    if ext == 'pdf':
        return _extract_pdf(filepath)
    elif ext in ['docx', 'doc']:
        return _extract_docx(filepath)
    elif ext == 'txt':
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    else:
        raise ValueError(f"Unsupported file type: {ext}")

def _extract_pdf(filepath):
    text = ""
    with open(filepath, 'rb') as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text

def _extract_docx(filepath):
    doc = docx.Document(filepath)
    return "\n".join([para.text for para in doc.paragraphs])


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
# AI-Powered Entity Extraction
# -----------------------------
def extract_entities(text):
    """
    Use AI to extract key contract entities:
    - Parties
    - Dates
    - Amounts
    - Obligations
    Returns valid JSON.
    """
    prompt = f"""
You are a highly skilled legal document assistant.

Extract key information from the following legal contract.
Return ONLY valid JSON with the following keys:
{{
    "parties": ["list of parties involved"],
    "dates": ["list of important dates"],
    "amounts": ["list of financial amounts"],
    "obligations": ["list of obligations"]
}}

Contract text:
{text[:8000]}
"""

    logging.info("📌 Sending prompt to AI model for entity extraction...")
    result = call_ai_model(prompt)
    logging.info(f"📄 AI Raw Output:\n{result}")
    
    # Clean the result
    result = clean_json_string(result)
    logging.info(f"🧹 Cleaned JSON:\n{result}")

    try:
        parsed = json.loads(result)
        # Ensure all required keys exist
        return {
            "parties": parsed.get("parties", []),
            "dates": parsed.get("dates", []),
            "amounts": parsed.get("amounts", []),
            "obligations": parsed.get("obligations", [])
        }
    except Exception as e:
        logging.error(f"❌ JSON parse error: {e} — using fallback parser.")
        return parse_entities_fallback(result)


# -----------------------------
# Fallback parser
# -----------------------------
def parse_entities_fallback(raw_output):
    """
    Basic fallback parsing if AI JSON fails.
    Returns empty lists.
    """
    return {
        "parties": [],
        "dates": [],
        "amounts": [],
        "obligations": []
    }


# -----------------------------
# AI Model Helper
# -----------------------------
def call_ai_model(prompt):
    """
    Calls the Groq API to generate entity extraction.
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
            "max_tokens": 1500,
            "temperature": 0.3
        }

        logging.info("⚡ Sending request to Groq API...")
        response = requests.post(url, headers=headers, json=data, timeout=60)
        response.raise_for_status()

        content = response.json()['choices'][0]['message']['content']
        return content

    except Exception as e:
        logging.error(f"❌ AI entity extraction failed: {e}")
        return "{}"