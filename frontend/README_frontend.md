# Disorder search UI

Open `index.html` in a browser after the API is running:

```bash
uvicorn Backend.main:app --reload --host 127.0.0.1 --port 8000
```

The page POSTs to `http://127.0.0.1:8000/search`. Override the base URL with `window.DSM_API` if needed.
