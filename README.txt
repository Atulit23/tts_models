Emotional Hindi TTS eval — dashboard bundle
=============================================

Unzip fully, then run locally (audio will not play correctly from inside the zip).

Quick start (macOS / Linux):
  cd eval_emotional_tts
  chmod +x RUN_LOCAL.sh
  ./RUN_LOCAL.sh

Manual:
  python3 -m venv .venv
  source .venv/bin/activate   # Windows: .venv\Scripts\activate
  pip install -r requirements-dashboard.txt
  streamlit run app/dashboard.py

Open http://127.0.0.1:8501 in your browser.

Layout matches the server repo: app/, config/, output/audio/, output/judge_v3_strict_results.*
WAVs are 48 kHz mono PCM16, stored uncompressed in the zip for reliable transfer.
