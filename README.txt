SchistoGuard AI V9 — English translation

Local computer:
  python -m pip install -r requirements.txt
  python -m streamlit run schistoguard_v9_en.py
  Demo Administrator / 21
  Separate English local SQLite database; original Korean V9 is left intact.

Online research demo:
  Upload app.py, schistoguard_v9_en.py and requirements.txt to a NEW GitHub
  repository, and deploy app.py on https://share.streamlit.io/.
  Demo Administrator / DemoAccess2026
  Resident demo access code: DemoAccess2026
  Synthetic data only. A separate temporary database is used for each session.
  Clinical image and personal symptom submissions are disabled in public mode.
  The original OpenStreetMap, resident/worker interfaces, survey input,
  admin features and Python model are retained; no real database is included.
  The server's persistence across browser sessions is not guaranteed.

Local self-test (passed on Python 3.12 with preinstalled ML/SQLite/Pillow):
  python schistoguard_v9_en.py --self-test
  Core validation: MAE 7.150667 vs simple mean baseline 6.813333 pp.
  Resident recovery, ticket privacy, map repair, data removal, staff removal
  and persistence tests passed. Full Streamlit UI and cloud execution not
  verified in this environment.
