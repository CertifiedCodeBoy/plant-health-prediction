# 🌱 Plant Health Detector API

FastAPI service providing leaf health prediction (healthy vs unhealthy) using a Keras model.

---

## 🚀 Run Locally

1. **(Optional)** Create a virtual environment:

   ```bash
   python -m venv .venv && .venv\Scripts\activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Start the server:

   ```bash
   python api_server.py
   ```

4. Open interactive API docs:
   [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 🌐 Endpoint

### **POST** `/predict`

- **Content-Type**: `multipart/form-data`
- **Field**: `file` (image: jpg/png/jpeg)

#### Example Response

```json
{
  "prob_unhealthy": 0.7321,
  "label": "unhealthy"
}
```

- `prob_unhealthy`: Model sigmoid output (0..1).
- **Threshold**: >0.5 → `unhealthy`.

---

## 🛠️ Examples

### cURL Example

```bash
curl -X POST -F "file=@sample.jpg" http://127.0.0.1:8000/predict
```

### JavaScript Fetch Example

```javascript
const fd = new FormData();
fd.append('file', fileInput.files[0]);
const res = await fetch('http://127.0.0.1:8000/predict', {
  method: 'POST',
  body: fd
});
const data = await res.json();
```

---

## ⚠️ Errors

- **400**: Invalid image (cannot parse upload).
- **500**: Model file missing or internal error.

---

## 🔒 CORS

Currently wide open (`*`). Tighten by editing `allow_origins` in `api_server.py`.

---

## 📂 Model File

- `plant_health_model.keras` must exist alongside `api_server.py`.
- **Re-loading**: Model loads lazily on the first request and is cached for subsequent calls.
- **Updating Model**: Replace `plant_health_model.keras` and restart the server.

---

## 🌐 Frontend Demo

See the `web/` directory (static HTML/JS) for a simple client.

- Open `web/index.html` in a browser.
- **Tip**: If using Chrome with local file restrictions, consider running a simple static server:

  ```bash
  python -m http.server 5500
  