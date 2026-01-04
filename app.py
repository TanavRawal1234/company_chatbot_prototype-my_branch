# app.py — For Single Agent System

from flask import Flask, request, jsonify, render_template
from rag_agent import *  # Import from your original single-agent script
import os

app = Flask(__name__)

UPLOAD_DOCS_FOLDER = "data/policies"
UPLOAD_DB_FOLDER = "data/databases"
os.makedirs(UPLOAD_DOCS_FOLDER, exist_ok=True)
os.makedirs(UPLOAD_DB_FOLDER, exist_ok=True)


@app.route("/")
def index():
    return render_template("index.html")


# ====================== UPLOAD DOCUMENT ======================
@app.route("/upload_document", methods=["POST"])
def upload_document():
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    allowed_exts = (".txt", ".pdf", ".docx", ".csv")
    if not file.filename.lower().endswith(allowed_exts):
        return jsonify({"error": "Only .txt, .pdf, .docx, .csv files allowed"}), 400

    save_path = os.path.join(UPLOAD_DOCS_FOLDER, file.filename)
    file.save(save_path)
    
    try:
        add_new_document(save_path)
        return jsonify({
            "success": True,
            "message": f"Document '{file.filename}' added and searchable!"
        })
    except Exception as e:
        print(f"Error uploading document: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/upload_database", methods=["POST"])
def upload_database():
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not file.filename.lower().endswith((".db", ".sqlite", ".sqlite3")):
        return jsonify({"error": "Only .db, .sqlite, .sqlite3 files allowed"}), 400

    temp_path = os.path.join(UPLOAD_DB_FOLDER, file.filename)
    file.save(temp_path)
    
    try:
        upload_database_file(temp_path)
        return jsonify({
            "success": True,
            "message": f"Database '{file.filename}' is now active!",
            "filename": "company.db"
        })
    except Exception as e:
        print(f"Error uploading database: {e}")
        return jsonify({"error": str(e)}), 500


# ====================== CHAT ======================
@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message", "").strip()
    if not user_message:
        return jsonify({"reply": "Please type a question."})

    try:
        # Call the single-agent answer_query function
        reply = answer_query(user_message)
        
        # Check for visualization
        has_plotly_script = 'plotly' in reply.lower() and '<script' in reply
        has_plotly_div = 'plotly-graph-div' in reply
        has_visualization = has_plotly_script or has_plotly_div
        
        # Debug logging
        print(f"Visualization detected: {has_visualization}")
        if has_visualization:
            print(f"Reply length: {len(reply)} characters")
        
        return jsonify({
            "reply": reply,
            "has_visualization": has_visualization
        })
        
    except ValueError as e:
        if "max iterations" in str(e).lower():
            print("Max iterations reached")
            return jsonify({
                "reply": """I had trouble completing your request. Please try:
1. Breaking your question into smaller parts
2. Being more specific about what you want
3. Asking for one thing at a time

Example: Instead of "Analyze everything and create charts", 
Try: "Show me a line chart of sales over time" """,
                "has_visualization": False
            })
        else:
            print(f"Error during query: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({
                "reply": f"Error: {str(e)}",
                "has_visualization": False
            })
    except Exception as e:
        print(f"Error during query: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "reply": "Sorry, I encountered an error. Please try again.",
            "has_visualization": False
        })


# ====================== FORCE REBUILD ======================
@app.route("/rebuild", methods=["POST"])
def rebuild():
    try:
        rebuild_agent()
        return jsonify({"success": True, "message": "Agent rebuilt!"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    print("\n" + "="*70)
    print("🚀 Starting Company RAG Chatbot (Single Agent)")
    print("="*70)
    print("\n📊 Features:")
    print("  • Document Search: Vector-based retrieval")
    print("  • SQL Queries: Full CRUD operations")
    print("  • Statistical Analysis: Advanced insights")
    print("  • Visualizations: Interactive Plotly charts")
    print("  • All-in-one ReAct Agent")
    print("\n→ Go to http://localhost:5000")
    print("="*70 + "\n")
    
    app.run(debug=True, port=5000)