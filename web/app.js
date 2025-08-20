// JS client for Plant Health Detector API

const fileInput = document.getElementById("fileInput");
const predictBtn = document.getElementById("predictBtn");
const statusEl = document.getElementById("status");
const previewImg = document.getElementById("preview");
const previewCard = document.getElementById("previewCard");
const resultCard = document.getElementById("resultCard");
const labelEl = document.getElementById("label");
const probBar = document.getElementById("probBar");
const probText = document.getElementById("probText");
const dropZone = document.getElementById("dropZone");

// Adjust if server hosted elsewhere
const API_BASE = "http://127.0.0.1:8000";

let currentFile = null;

function resetResult() {
  resultCard.hidden = true;
  probBar.style.width = "0%";
  probText.textContent = "";
  labelEl.textContent = "";
}

function setStatus(msg) {
  statusEl.textContent = msg;
}

function loadPreview(file) {
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  previewCard.hidden = false;
}

fileInput.addEventListener("change", () => {
  resetResult();
  const file = fileInput.files[0];
  if (!file) {
    predictBtn.disabled = true;
    setStatus("Waiting for image...");
    return;
  }
  currentFile = file;
  predictBtn.disabled = false;
  loadPreview(file);
  setStatus("Ready. Click Predict.");
});

predictBtn.addEventListener("click", async () => {
  if (!currentFile) return;
  predictBtn.disabled = true;
  setStatus("Uploading & predicting...");
  resetResult();
  try {
    const fd = new FormData();
    fd.append("file", currentFile, currentFile.name);
    const res = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      body: fd,
    });
    if (!res.ok) {
      throw new Error(`Server ${res.status}`);
    }
    const data = await res.json();
    const prob = data.prob_unhealthy;
    const pct = (prob * 100).toFixed(1);
    labelEl.textContent = data.label === "unhealthy" ? "Unhealthy" : "Healthy";
    labelEl.className =
      "label " + (data.label === "unhealthy" ? "bad" : "good");
    probBar.style.width = pct + "%";
    probText.textContent = `Unhealthy probability: ${pct}%`;
    resultCard.hidden = false;
    setStatus("Done");
  } catch (err) {
    console.error(err);
    setStatus("Error: " + err.message);
  } finally {
    predictBtn.disabled = false;
  }
});

// Drag & drop support
["dragenter", "dragover"].forEach((evt) =>
  dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropZone.classList.add("drag");
  })
);
["dragleave", "drop"].forEach((evt) =>
  dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag");
  })
);

dropZone.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files[0];
  if (file) {
    fileInput.files = e.dataTransfer.files; // triggers change event
    fileInput.dispatchEvent(new Event("change"));
  }
});

// Keyboard accessibility
predictBtn.addEventListener("keyup", (e) => {
  if (e.key === "Enter") predictBtn.click();
});

document.addEventListener("paste", (e) => {
  if (e.clipboardData) {
    const items = e.clipboardData.files;
    if (items && items[0]) {
      fileInput.files = items;
      fileInput.dispatchEvent(new Event("change"));
      setStatus("Image pasted. Ready.");
    }
  }
});
