// ── File input display ──────────────────────────────
const fileInput = document.getElementById('file-input');
const fileNameDiv = document.getElementById('file-name');

if (fileInput && fileNameDiv) {
  fileInput.addEventListener('change', function () {
    if (this.files && this.files[0]) {
      fileNameDiv.textContent = '✅ ' + this.files[0].name;
    }
  });
}

// ── Drag and drop ───────────────────────────────────
const dropZone = document.getElementById('drop-zone');

if (dropZone && fileInput) {
  dropZone.addEventListener('click', () => fileInput.click());

  dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
  });

  dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('drag-over');
  });

  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    if (e.dataTransfer.files.length) {
      fileInput.files = e.dataTransfer.files;
      fileInput.dispatchEvent(new Event('change'));
    }
  });
}

// ── Image preview ───────────────────────────────────
if (fileInput) {
  fileInput.addEventListener('change', function () {
    const file = this.files[0];
    if (!file) return;
    const previewWrap = document.getElementById('preview-wrap');
    const previewImg  = document.getElementById('preview-img');
    if (previewWrap && previewImg && file.type.startsWith('image/')) {
      const reader = new FileReader();
      reader.onload = (e) => {
        previewImg.src = e.target.result;
        previewWrap.style.display = 'block';
      };
      reader.readAsDataURL(file);
    }
  });
}

// ── Scan overlay on form submit ─────────────────────
const uploadForm = document.getElementById('upload-form');
const scanOverlay = document.getElementById('scan-overlay');

if (uploadForm && scanOverlay) {
  uploadForm.addEventListener('submit', () => {
    scanOverlay.style.display = 'flex';
  });
}

// ── Confidence bar animation ────────────────────────
window.addEventListener('load', () => {
  const fill = document.querySelector('.conf-fill');
  if (fill) {
    const width = fill.style.width;
    fill.style.width = '0%';
    setTimeout(() => { fill.style.width = width; }, 200);
  }
});
