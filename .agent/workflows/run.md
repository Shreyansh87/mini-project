---
description: Run the Super Lung Change Tracker project locally
---

// turbo-all

1. Install Python dependencies:
```bash
py -m pip install -r requirements.txt
```

2. Start the FastAPI server with auto-reload:
```bash
py -m uvicorn app:app --reload
```

3. Open the app in your browser at: http://127.0.0.1:8000

API docs are available at: http://127.0.0.1:8000/docs
