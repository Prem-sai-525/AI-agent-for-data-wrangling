from flask import Flask, request, jsonify, send_from_directory, send_file
from flask_cors import CORS
from utils import save_upload
from agent import wrangler_agent
import os
import traceback
import threading
import uuid

app = Flask(__name__, static_folder='.')
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPORTS_DIR = os.path.join(BASE_DIR, "exports")

# In-memory job store
jobs = {}

@app.route('/')
def index():
    return send_file('index.html')

@app.route('/exports/<path:filename>')
def serve_export(filename):
    return send_from_directory(EXPORTS_DIR, filename)

# 🚀 START JOB (NON-BLOCKING)
@app.route('/wrangle', methods=['POST'])
def start_wrangling():
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file provided."}), 400

        file = request.files['file']
        input_path = save_upload(file)

        job_id = str(uuid.uuid4())
        jobs[job_id] = {"status": "processing"}

        # ✅ Capture request data BEFORE thread
        base_url = request.host_url

        def run_job():
            try:
                print(f"📂 Processing: {input_path}")

                final_state = wrangler_agent.invoke({
                    "file_path": input_path,
                    "code": None,
                    "error": None,
                    "summary": [],
                    "output_path": None,
                    "iteration": 0,
                    "analysis": None,
                    "data_profile": None,
                })

                if final_state.get("error"):
                    jobs[job_id] = {
                        "status": "error",
                        "error": final_state["error"]
                    }
                    return

                if not final_state.get("output_path"):
                    jobs[job_id] = {
                        "status": "error",
                        "error": "No output file produced."
                    }
                    return

                filename = os.path.basename(final_state["output_path"])

                # ✅ SAFE: use captured base_url
                file_url = base_url + f"exports/{filename}"

                print(f"✅ Job {job_id} done")

                jobs[job_id] = {
                    "status": "done",
                    "summary": final_state["summary"],
                    "file_url": file_url
                }

            except Exception as e:
                print("❌ BACKGROUND ERROR:")
                traceback.print_exc()
                jobs[job_id] = {
                    "status": "error",
                    "error": str(e)
                }

        # Run in background
        threading.Thread(target=run_job).start()

        return jsonify({"job_id": job_id})

    except Exception as e:
        print("❌ CRITICAL ERROR:")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# 🔁 CHECK STATUS
@app.route('/status/<job_id>')
def check_status(job_id):
    job = jobs.get(job_id)

    if not job:
        return jsonify({"error": "Invalid job ID"}), 404

    return jsonify(job)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)