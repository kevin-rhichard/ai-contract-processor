from flask import Flask, render_template, request, jsonify
import os
import time
import gc
import logging
from werkzeug.utils import secure_filename

# Import utility functions
from utils.entity_extraction import extract_text, extract_entities
from utils.clause_analysis import analyze_clauses, generate_summary
from utils.risk_scoring import calculate_risk_score, get_risk_details

# ---------------------------------------------------------
# Flask app configuration
# ---------------------------------------------------------
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
app.config['ALLOWED_EXTENSIONS'] = {'pdf', 'docx', 'doc', 'txt'}

# Create upload directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

logging.basicConfig(level=logging.INFO)

# ---------------------------------------------------------
# Utility: Check if file type is allowed
# ---------------------------------------------------------
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

# ---------------------------------------------------------
# Route: Home Page
# ---------------------------------------------------------
@app.route('/')
def index():
    return render_template('index.html')

# ---------------------------------------------------------
# Route: Upload Contract and Process
# ---------------------------------------------------------
@app.route('/upload', methods=['POST'])
def upload_contract():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Allowed: PDF, DOCX, TXT'}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    try:
        logging.info(f"📄 Processing file: {filename}")
        file.save(filepath)

        # Step 1: Extract text
        logging.info("📌 Extracting text...")
        text = extract_text(filepath)
        logging.info(f"✅ Extracted {len(text)} characters")

        # Step 2: Extract entities
        logging.info("📌 Extracting entities...")
        entities = extract_entities(text)
        logging.info(f"✅ Entities extracted: {entities}")

        # Step 3: Analyze clauses
        logging.info("📌 Analyzing clauses...")
        clauses = analyze_clauses(text)
        logging.info(f"✅ Clauses found: {list(clauses.keys())}")
        
        # Log which clauses have content
        non_empty = [k for k, v in clauses.items() if v and v.strip()]
        logging.info(f"📋 Non-empty clauses: {non_empty}")

        # Step 4: Generate summary
        logging.info("📌 Generating summary...")
        summary = generate_summary(text, entities, clauses)
        logging.info(f"✅ Summary generated ({len(summary)} chars)")

        # Step 5: Risk scoring
        logging.info("📌 Calculating risk score...")
        risk_data = calculate_risk_score(clauses)
        risk_score = risk_data.get("risk_score", 0)
        risk_description = risk_data.get("risk_description", "No description available")
        logging.info(f"⚡ Risk score: {risk_score}")
        logging.info(f"📝 Risk description: {risk_description}")

        # Step 6: Get risk details
        logging.info("📌 Getting risk details...")
        risk_details = get_risk_details(clauses)
        logging.info(f"✅ Risk details retrieved: {len(risk_details)} items")
        
        # Log each risk detail for debugging
        for idx, detail in enumerate(risk_details):
            logging.info(f"   Risk detail {idx+1}: {detail.get('clause', 'N/A')} - {detail.get('risk_level', 'N/A')}")

        # Step 7: Cleanup
        gc.collect()
        time.sleep(0.3)
        try:
            os.remove(filepath)
        except PermissionError:
            logging.warning(f"⚠️ Could not delete file (still in use): {filepath}")

        # Step 8: Prepare response
        response_data = {
            'success': True,
            'summary': summary,
            'entities': entities,
            'clauses': clauses,
            'risk_score': risk_score,
            'risk_description': risk_description,
            'risk_details': risk_details
        }
        
        logging.info(f"📤 Sending response with {len(risk_details)} risk details")
        return jsonify(response_data)

    except Exception as e:
        logging.error(f"❌ Error processing contract: {e}", exc_info=True)
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
            except PermissionError:
                logging.warning(f"⚠️ Could not delete file (still in use): {filepath}")
        return jsonify({'error': f'Error processing contract: {str(e)}'}), 500

# ---------------------------------------------------------
# App entry point
# ---------------------------------------------------------
if __name__ == '__main__':
    app.run(debug=True, port=5000)