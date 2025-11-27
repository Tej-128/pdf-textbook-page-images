import os
import io
import shutil
import tempfile
from typing import Optional, List, Tuple

import fitz  # PyMuPDF
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from PIL import Image
import numpy as np
import easyocr

# ----------------------------
# FastAPI app + CORS
# ----------------------------

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all origins (you can tighten later)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize EasyOCR reader once
reader = easyocr.Reader(["en"], gpu=False)


# ----------------------------
# Helper: detect textbook page number (corner-based OCR)
# ----------------------------

def detect_page_number(image: Image.Image) -> Optional[int]:
    """
    Detect the printed textbook page number from a page image.

    Strategy:
    - Crop 4 corner zones: top-left, top-right, bottom-left, bottom-right
    - Run EasyOCR with a digit-only allowlist in each zone
    - Collect numeric candidates with confidence scores
    - Prefer bottom corners slightly (typical page-number position)
    - Return the best numeric candidate by weighted confidence

    Returns:
        int page number if a reliable numeric candidate is found, else None.
    """
    w, h = image.size

    # Size of corner zones as fractions of page size
    corner_width = int(w * 0.25)
    corner_height = int(h * 0.12)

    # Define corner regions (left, top, right, bottom)
    regions = {
        "top_left": (0, 0, corner_width, corner_height),
        "top_right": (w - corner_width, 0, w, corner_height),
        "bottom_left": (0, h - corner_height, corner_width, h),
        "bottom_right": (w - corner_width, h - corner_height, w, h),
    }

    # Slight preference for bottom corners
    region_weights = {
        "top_left": 1.0,
        "top_right": 1.0,
        "bottom_left": 1.2,
        "bottom_right": 1.2,
    }

    candidates: List[Tuple[int, float]] = []  # (value, weighted_conf)

    for name, (left, top, right, bottom) in regions.items():
        cropped = image.crop((left, top, right, bottom))
        np_img = np.array(cropped)

        # Restrict OCR to digits only to avoid noise from text
        try:
            result = reader.readtext(np_img, detail=1, allowlist="0123456789")
        except TypeError:
            # If this version of easyocr doesn't support allowlist, fallback
            result = reader.readtext(np_img, detail=1)

        for bbox, text, conf in result:
            # Extract only digits from the recognized text
            cleaned = "".join(ch for ch in text if ch.isdigit())
            if not cleaned:
                continue

            # Ignore excessively long sequences (usually noise)
            if len(cleaned) > 5:
                continue

            try:
                value = int(cleaned)
            except ValueError:
                continue

            # Weighted confidence (slight preference for bottom corners)
            weight = region_weights.get(name, 1.0)
            weighted_conf = conf * weight

            candidates.append((value, weighted_conf))

    if not candidates:
        return None

    # Choose the candidate with the highest weighted confidence
    candidates.sort(key=lambda x: x[1], reverse=True)
    best_value, best_score = candidates[0]

    # Optional: minimum score threshold to reject very weak detections
    MIN_SCORE = 0.3
    if best_score < MIN_SCORE:
        return None

    return best_value


# ----------------------------
# Helper: build mapping of PDF index -> printed page number
# (used for "printed page numbers" mode)
# ----------------------------

def build_page_number_map(doc: fitz.Document) -> List[Optional[int]]:
    """
    Scan the entire PDF once and build a list where index = PDF page index,
    value = detected printed page number (or None if not detected before
    the sequence starts).

    We apply a simple sequence smoothing:
    - Once we find the first real page number, we assume subsequent pages
      usually increase by +1.
    - If OCR result is close to expected, we trust it.
    - If OCR fails on some page, we continue the sequence using +1.
    """
    page_numbers: List[Optional[int]] = []
    last_detected: Optional[int] = None
    first_real_number_found = False

    for page_index in range(doc.page_count):
        page = doc.load_page(page_index)

        # Moderate DPI is enough for mapping (faster than 300 DPI)
        zoom = 150 / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)

        img_data = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_data))

        raw_number = detect_page_number(img)

        if raw_number is not None:
            if not first_real_number_found:
                # First reliable Arabic page number encountered
                first_real_number_found = True
                detected = raw_number
            else:
                expected_next = (last_detected or raw_number) + 1

                if last_detected is None:
                    detected = raw_number
                elif abs(raw_number - expected_next) <= 2:
                    detected = raw_number
                else:
                    detected = expected_next
        else:
            if first_real_number_found and last_detected is not None:
                detected = last_detected + 1
            else:
                detected = None  # preface / unknown

        if detected is not None:
            last_detected = detected

        page_numbers.append(detected)

    return page_numbers


# ----------------------------
# Frontend: Single-page UI with local + Google Drive hooks
# ----------------------------

@app.get("/", response_class=HTMLResponse)
async def index():
    html = """
    <!doctype html>
    <html>
    <head>
        <title>PDF Textbook → Page Images</title>
        <meta charset="utf-8"/>
        <style>
            body { font-family: Arial, sans-serif; max-width: 900px; margin: 40px auto; }
            h1 { font-size: 24px; margin-bottom: 10px; }
            h2 { font-size: 18px; margin-top: 30px; }
            label { display:block; margin-top: 15px; font-weight: bold; }
            input[type="text"], input[type="number"] { width: 100%; padding: 6px; box-sizing: border-box; }
            input[type="checkbox"] { margin-right: 5px; }
            .row { display:flex; gap:10px; }
            .row > div { flex:1; }
            button { margin-top:10px; padding:9px 16px; cursor:pointer; }
            #log { margin-top:20px; border:1px solid #ccc; padding:10px; height:180px; overflow:auto; font-size: 13px; white-space: pre-wrap; background:#fafafa; }
            .section { border:1px solid #ddd; padding:15px; margin-top:15px; border-radius:6px; background:#fdfdfd; }
            .small { font-size: 12px; color:#666; }
            .drive-btn { background:#1a73e8; color:white; border:none; border-radius:4px; }
            .drive-btn:disabled { background:#a0c1f7; cursor:not-allowed; }
        </style>
        <script type="text/javascript" src="https://apis.google.com/js/api.js"></script>
    </head>
    <body>
        <h1>PDF Textbook → Page Images</h1>
        <p class="small">
            Upload a PDF (local or from Google Drive), select pages by <b>PDF index</b> or
            by <b>printed textbook page numbers</b>, and the system will:
            <br>- Render each selected page as a high-res image
            <br>- Detect the printed textbook page number via OCR
            <br>- Name files as &lt;page-number&gt;.png inside your chosen subfolder
        </p>

        <div class="section">
            <h2>1. Source PDF</h2>
            <label>Choose PDF from your computer</label>
            <input type="file" id="pdfInput" accept="application/pdf" />

            <p style="margin:10px 0; font-weight:bold; text-align:center;">OR</p>

            <button type="button" id="drivePickFileBtn" class="drive-btn">Choose PDF from Google Drive</button>
            <div class="small">
                <span id="driveFileStatus">No Drive file selected.</span>
            </div>
        </div>

        <div class="section">
            <h2>2. Page Selection</h2>

            <label>
                <input type="radio" name="pageMode" value="pdf" checked />
                Use PDF page range (1-based)
            </label>
            <div class="row" id="pdfPageControls">
                <div>
                    <label>PDF Start Page (1-based)</label>
                    <input type="number" id="start_page" min="1" value="1" />
                </div>
                <div>
                    <label>PDF End Page (leave empty for last page)</label>
                    <input type="number" id="end_page" min="1" />
                </div>
            </div>
            <p class="small" id="pdfHelp">
                These are PDF page indices as shown by your PDF viewer (e.g., 1–47).
                The tool will still auto-detect the printed textbook page numbers.
            </p>

            <label style="margin-top:15px;">
                <input type="radio" name="pageMode" value="printed" />
                Use printed textbook page numbers (OCR)
            </label>
            <div id="printedPageControls" style="display:none;">
                <div class="row">
                    <div>
                        <label>Printed Start Page (optional)</label>
                        <input type="number" id="printed_start_page" min="1" />
                    </div>
                    <div>
                        <label>Printed End Page (optional)</label>
                        <input type="number" id="printed_end_page" min="1" />
                    </div>
                </div>
                <label style="margin-top:10px;">Or specific printed pages (comma-separated)</label>
                <input type="text" id="printed_specific_pages" placeholder="e.g. 574, 576, 580" />
                <p class="small">
                    You can enter a printed page range, specific printed pages, or both.
                    The tool will scan the entire PDF, find pages whose <b>printed</b> numbers
                    match, and export only those.
                </p>
            </div>
        </div>

        <div class="section">
            <h2>3. Output Settings</h2>
            <label>Output Subfolder Name (inside ZIP or Drive folder)</label>
            <input type="text" id="subfolder" placeholder="e.g. Ear Anatomy pages 574-580" />

            <label style="margin-top:10px;">Destination</label>
            <div>
                <label><input type="radio" name="destMode" value="download" checked /> Download ZIP to this computer</label><br/>
                <label><input type="radio" name="destMode" value="drive" /> Save ZIP to Google Drive</label>
            </div>

            <div id="driveDestSection" style="display:none; margin-top:10px;">
                <button type="button" id="drivePickFolderBtn" class="drive-btn" disabled>Choose destination folder in Drive</button>
                <div class="small">
                    <span id="driveFolderStatus">No destination folder selected.</span>
                </div>
            </div>
        </div>

        <div class="section">
            <h2>4. Run Conversion</h2>
            <button id="convertBtn">Convert &amp; Process</button>
            <div id="log"></div>
        </div>

        <script>
            const logDiv = document.getElementById('log');
            function log(msg) {
                const now = new Date().toLocaleTimeString();
                logDiv.textContent += "[" + now + "] " + msg + "\\n";
                logDiv.scrollTop = logDiv.scrollHeight;
            }

            const pdfInput = document.getElementById('pdfInput');
            const startPageInput = document.getElementById('start_page');
            const endPageInput = document.getElementById('end_page');
            const subfolderInput = document.getElementById('subfolder');
            const convertBtn = document.getElementById('convertBtn');
            const drivePickFileBtn = document.getElementById('drivePickFileBtn');
            const drivePickFolderBtn = document.getElementById('drivePickFolderBtn');
            const driveFileStatus = document.getElementById('driveFileStatus');
            const driveFolderStatus = document.getElementById('driveFolderStatus');
            const driveDestSection = document.getElementById('driveDestSection');

            const pageModeRadios = document.querySelectorAll('input[name="pageMode"]');
            const pdfPageControls = document.getElementById('pdfPageControls');
            const printedPageControls = document.getElementById('printedPageControls');

            const printedStartInput = document.getElementById('printed_start_page');
            const printedEndInput = document.getElementById('printed_end_page');
            const printedSpecificInput = document.getElementById('printed_specific_pages');

            let destinationMode = "download";
            let driveAccessToken = null;
            let drivePickedFile = null;
            let drivePickedFolder = null;
            let lastBlobFromDrive = null;

            document.querySelectorAll('input[name="destMode"]').forEach(r => {
                r.addEventListener('change', () => {
                    destinationMode = r.value;
                    if (destinationMode === "drive") {
                        driveDestSection.style.display = "block";
                        drivePickFolderBtn.disabled = false;
                    } else {
                        driveDestSection.style.display = "none";
                    }
                });
            });

            function updatePageModeUI() {
                const selected = document.querySelector('input[name="pageMode"]:checked').value;
                if (selected === "pdf") {
                    pdfPageControls.style.display = "flex";
                    printedPageControls.style.display = "none";
                } else {
                    pdfPageControls.style.display = "none";
                    printedPageControls.style.display = "block";
                }
            }

            pageModeRadios.forEach(r => {
                r.addEventListener('change', updatePageModeUI);
            });

            updatePageModeUI();

            // -----------------------------
            // Google Drive credentials
            // -----------------------------
            const GOOGLE_API_KEY   = "AIzaSyCA3_MtTW-v8ZJtfe-xN9YpGfpn88lpcm0";
            const GOOGLE_CLIENT_ID = "342255138128-00nfpk447jsnh7uidg2rf0a9kbodbjc5.apps.googleusercontent.com";
            const GOOGLE_APP_ID    = "342255138128";
            // ---------------------------------------------------------------

            const SCOPES = [
                "https://www.googleapis.com/auth/drive.file",
                "https://www.googleapis.com/auth/drive.readonly"
            ].join(" ");

            let pickerApiLoaded = false;

            function onGapiLoad() {
                gapi.load('client:auth2', initAuth);
                gapi.load('picker', () => {
                    pickerApiLoaded = true;
                    log("Google Picker API loaded.");
                });
            }

            function initAuth() {
                gapi.client.init({
                    apiKey: GOOGLE_API_KEY,
                    clientId: GOOGLE_CLIENT_ID,
                    scope: SCOPES
                }).then(() => {
                    const authInstance = gapi.auth2.getAuthInstance();
                    if (!authInstance.isSignedIn.get()) {
                        authInstance.signIn().then(() => {
                            driveAccessToken = authInstance.currentUser.get().getAuthResponse().access_token;
                            log("Signed into Google Drive.");
                        });
                    } else {
                        driveAccessToken = authInstance.currentUser.get().getAuthResponse().access_token;
                        log("Already signed into Google Drive.");
                    }
                }).catch(err => {
                    console.error("Error initializing Google API client", err);
                    log("Error initializing Google API client. Check console.");
                });
            }

            function ensureDriveAuth(callback) {
                const authInstance = gapi.auth2.getAuthInstance();
                if (!authInstance) {
                    log("Google auth not initialized.");
                    return;
                }
                if (!authInstance.isSignedIn.get()) {
                    authInstance.signIn().then(() => {
                        driveAccessToken = authInstance.currentUser.get().getAuthResponse().access_token;
                        callback();
                    });
                } else {
                    driveAccessToken = authInstance.currentUser.get().getAuthResponse().access_token;
                    callback();
                }
            }

            drivePickFileBtn.addEventListener('click', () => {
                if (!pickerApiLoaded) {
                    log("Picker not yet loaded. Please wait a moment.");
                    return;
                }
                ensureDriveAuth(() => {
                    const view = new google.picker.DocsView(google.picker.ViewId.DOCS)
                        .setIncludeFolders(false)
                        .setSelectFolderEnabled(false)
                        .setMimeTypes("application/pdf");

                    const picker = new google.picker.PickerBuilder()
                        .setAppId(GOOGLE_APP_ID)
                        .setOAuthToken(driveAccessToken)
                        .setDeveloperKey(GOOGLE_API_KEY)
                        .addView(view)
                        .setTitle("Select PDF from Google Drive")
                        .setCallback(pickerFileCallback)
                        .build();
                    picker.setVisible(true);
                });
            });

            function pickerFileCallback(data) {
                if (data.action === google.picker.Action.PICKED) {
                    const doc = data.docs[0];
                    drivePickedFile = {
                        id: doc.id,
                        name: doc.name,
                        mimeType: doc.mimeType
                    };
                    driveFileStatus.textContent = "Selected: " + doc.name + " (from Drive)";
                    log("Drive file selected: " + doc.name);
                    fetchPdfFromDrive(drivePickedFile.id);
                } else if (data.action === google.picker.Action.CANCEL) {
                    log("Drive file picker cancelled.");
                }
            }

            function fetchPdfFromDrive(fileId) {
                if (!driveAccessToken) {
                    log("No Drive access token. Unable to download file.");
                    return;
                }
                log("Downloading PDF from Drive...");
                fetch("https://www.googleapis.com/drive/v3/files/" + encodeURIComponent(fileId) + "?alt=media", {
                    headers: {
                        "Authorization": "Bearer " + driveAccessToken
                    }
                }).then(resp => resp.blob())
                  .then(blob => {
                      lastBlobFromDrive = blob;
                      log("PDF downloaded from Drive and ready for conversion.");
                  })
                  .catch(err => {
                      console.error("Error fetching PDF from Drive", err);
                      log("Error downloading PDF from Drive. Check console.");
                  });
            }

            drivePickFolderBtn.addEventListener('click', () => {
                if (!pickerApiLoaded) {
                    log("Picker not yet loaded. Please wait a moment.");
                    return;
                }
                ensureDriveAuth(() => {
                    const view = new google.picker.DocsView(google.picker.ViewId.FOLDERS)
                        .setIncludeFolders(true)
                        .setSelectFolderEnabled(true);

                    const picker = new google.picker.PickerBuilder()
                        .setAppId(GOOGLE_APP_ID)
                        .setOAuthToken(driveAccessToken)
                        .setDeveloperKey(GOOGLE_API_KEY)
                        .addView(view)
                        .setTitle("Select destination folder in Google Drive")
                        .setSelectableMimeTypes("application/vnd.google-apps.folder")
                        .setCallback(pickerFolderCallback)
                        .build();
                    picker.setVisible(true);
                });
            });

            function pickerFolderCallback(data) {
                if (data.action === google.picker.Action.PICKED) {
                    const doc = data.docs[0];
                    drivePickedFolder = {
                        id: doc.id,
                        name: doc.name
                    };
                    driveFolderStatus.textContent = "Destination folder: " + doc.name;
                    log("Drive folder selected: " + doc.name);
                } else if (data.action === google.picker.Action.CANCEL) {
                    log("Drive folder picker cancelled.");
                }
            }

            convertBtn.addEventListener('click', async () => {
                logDiv.textContent = "";
                log("Starting conversion...");

                const subfolder = subfolderInput.value.trim();
                if (!subfolder) {
                    alert("Please enter an output subfolder name.");
                    return;
                }

                const pageMode = document.querySelector('input[name="pageMode"]:checked').value;

                const formData = new FormData();

                let pdfFileToSend = null;

                if (lastBlobFromDrive) {
                    pdfFileToSend = new File([lastBlobFromDrive], drivePickedFile?.name || "drive_file.pdf", {
                        type: "application/pdf"
                    });
                } else if (pdfInput.files.length > 0) {
                    pdfFileToSend = pdfInput.files[0];
                } else {
                    alert("Please choose a PDF (either from your computer or from Google Drive).");
                    return;
                }

                formData.append("pdf", pdfFileToSend);
                formData.append("subfolder", subfolder);
                formData.append("page_mode", pageMode);

                if (pageMode === "pdf") {
                    const startPage = startPageInput.value;
                    const endPage = endPageInput.value;

                    if (startPage) formData.append("start_page", startPage);
                    if (endPage) formData.append("end_page", endPage);
                } else {
                    const printedStart = printedStartInput.value.trim();
                    const printedEnd = printedEndInput.value.trim();
                    const printedSpecific = printedSpecificInput.value.trim();

                    if (!printedStart && !printedEnd && !printedSpecific) {
                        alert("Please enter a printed page range or specific printed pages.");
                        return;
                    }

                    if (printedStart) formData.append("printed_start", printedStart);
                    if (printedEnd) formData.append("printed_end", printedEnd);
                    if (printedSpecific) formData.append("printed_specific", printedSpecific);
                }

                log("Uploading PDF to server and starting conversion...");

                try {
                    const resp = await fetch("/convert", {
                        method: "POST",
                        body: formData
                    });

                    if (!resp.ok) {
                        const text = await resp.text();
                        log("Server error: " + text);
                        alert("Conversion failed. See log for details.");
                        return;
                    }

                    const blob = await resp.blob();
                    log("Conversion complete. ZIP received from server.");

                    if (destinationMode === "download") {
                        const url = window.URL.createObjectURL(blob);
                        const a = document.createElement("a");
                        a.href = url;
                        a.download = subfolder.replace(/[^a-zA-Z0-9-_]+/g, "_") + ".zip";
                        document.body.appendChild(a);
                        a.click();
                        a.remove();
                        window.URL.revokeObjectURL(url);
                        log("ZIP downloaded to your computer.");
                    } else if (destinationMode === "drive") {
                        if (!drivePickedFolder) {
                            alert("Please choose a destination folder in Google Drive.");
                            return;
                        }
                        if (!driveAccessToken) {
                            alert("Google Drive not authorized. Please sign in again.");
                            return;
                        }
                        log("Uploading ZIP to Google Drive...");
                        await uploadZipToDrive(blob, subfolder, drivePickedFolder.id);
                        log("ZIP uploaded to Google Drive folder: " + drivePickedFolder.name);
                    }

                } catch (err) {
                    console.error(err);
                    log("Unexpected error: " + err);
                    alert("Unexpected error. See log / console.");
                }
            });

            async function uploadZipToDrive(blob, subfolderName, folderId) {
                const fileName = subfolderName.replace(/[^a-zA-Z0-9-_]+/g, "_") + ".zip";
                const metadata = {
                    name: fileName,
                    parents: [folderId]
                };

                const boundary = "-------314159265358979323846";
                const delimiter = "\\r\\n--" + boundary + "\\r\\n";
                const closeDelimiter = "\\r\\n--" + boundary + "--";

                const reader = new FileReader();
                const readBlob = await new Promise((resolve, reject) => {
                    reader.onload = () => resolve(reader.result);
                    reader.onerror = reject;
                    reader.readAsBinaryString(blob);
                });

                const contentType = "application/zip";
                const base64Data = btoa(readBlob);
                const multipartRequestBody =
                    delimiter +
                    "Content-Type: application/json; charset=UTF-8\\r\\n\\r\\n" +
                    JSON.stringify(metadata) +
                    delimiter +
                    "Content-Type: " + contentType + "\\r\\n" +
                    "Content-Transfer-Encoding: base64\\r\\n\\r\\n" +
                    base64Data +
                    closeDelimiter;

                const response = await fetch("https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart", {
                    method: "POST",
                    headers: {
                        "Authorization": "Bearer " + driveAccessToken,
                        "Content-Type": "multipart/related; boundary=" + boundary
                    },
                    body: multipartRequestBody
                });

                if (!response.ok) {
                    const text = await response.text();
                    console.error("Drive upload error:", text);
                    log("Drive upload failed. Check console.");
                    throw new Error("Drive upload failed");
                }
            }

            function startGapi() {
                if (typeof gapi === "undefined") {
                    console.warn("gapi not yet loaded.");
                    return;
                }
                gapi.load("client:auth2", () => {
                    log("Google API client loaded.");
                    gapi.client.init({
                        apiKey: GOOGLE_API_KEY,
                        clientId: GOOGLE_CLIENT_ID,
                        scope: SCOPES
                    }).then(() => {
                        const authInstance = gapi.auth2.getAuthInstance();
                        if (!authInstance.isSignedIn.get()) {
                            log("Google user not signed in yet.");
                        } else {
                            driveAccessToken = authInstance.currentUser.get().getAuthResponse().access_token;
                            log("Google user already signed in.");
                        }
                    }).catch(err => {
                        console.error("Error initializing gapi client", err);
                    });
                });
                gapi.load("picker", () => {
                    pickerApiLoaded = true;
                    log("Google Picker loaded.");
                });
            }

            window.addEventListener("load", () => {
                if (typeof gapi !== "undefined") {
                    startGapi();
                } else {
                    log("gapi script not ready; Google Drive features may not work until refreshed.");
                }
            });
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html)


# ----------------------------
# Backend: /convert endpoint
# ----------------------------

@app.post("/convert")
async def convert_pdf(
    pdf: UploadFile = File(...),
    subfolder: str = Form(...),
    page_mode: str = Form("pdf"),  # "pdf" or "printed"
    start_page: Optional[int] = Form(None),
    end_page: Optional[int] = Form(None),
    printed_start: Optional[str] = Form(None),
    printed_end: Optional[str] = Form(None),
    printed_specific: Optional[str] = Form(None),
):
    if not subfolder.strip():
        return JSONResponse(status_code=400, content={"error": "Subfolder name is required."})

    if page_mode not in {"pdf", "printed"}:
        return JSONResponse(status_code=400, content={"error": "Invalid page_mode. Must be 'pdf' or 'printed'."})

    tmp_dir = tempfile.mkdtemp(prefix="pdf2img_")
    pdf_path = os.path.join(tmp_dir, "input.pdf")

    try:
        # Save uploaded PDF to temp file
        with open(pdf_path, "wb") as f:
            contents = await pdf.read()
            f.write(contents)

        doc = fitz.open(pdf_path)
        total_pages = doc.page_count

        # Output directory inside temp
        output_dir = os.path.join(tmp_dir, "out", subfolder)
        os.makedirs(output_dir, exist_ok=True)

        # ---------------------------------
        # MODE 1: PDF page range (existing behavior)
        # ---------------------------------
        if page_mode == "pdf":
            if start_page is None or start_page < 1:
                start_idx = 0
            else:
                start_idx = start_page - 1

            if end_page is None or end_page > total_pages:
                end_idx = total_pages - 1
            else:
                end_idx = end_page - 1

            if start_idx > end_idx or start_idx >= total_pages:
                doc.close()
                shutil.rmtree(tmp_dir, ignore_errors=True)
                return JSONResponse(status_code=400, content={"error": "Invalid page range."})

            last_detected_page_number: Optional[int] = None
            first_real_number_found: bool = False

            for page_index in range(start_idx, end_idx + 1):
                page = doc.load_page(page_index)

                # Render at 300 DPI for good OCR quality
                zoom = 300 / 72.0
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat, alpha=False)

                img_data = pix.tobytes("png")
                img = Image.open(io.BytesIO(img_data))

                raw_number = detect_page_number(img)

                # --- Sequence validation + fallback ---
                if raw_number is not None:
                    if not first_real_number_found:
                        first_real_number_found = True
                        detected = raw_number
                    else:
                        expected_next = (last_detected_page_number or raw_number) + 1
                        if last_detected_page_number is None:
                            detected = raw_number
                        elif abs(raw_number - expected_next) <= 2:
                            detected = raw_number
                        else:
                            detected = expected_next
                else:
                    if first_real_number_found and last_detected_page_number is not None:
                        detected = last_detected_page_number + 1
                    else:
                        detected = page_index + 1  # fallback for very early pages

                last_detected_page_number = detected

                filename = f"{detected}.png"
                out_path = os.path.join(output_dir, filename)
                img.save(out_path, format="PNG")

        # ---------------------------------
        # MODE 2: Printed textbook page numbers (OCR-based selection)
        # ---------------------------------
        else:
            # Parse desired printed page numbers from inputs
            desired_numbers = set()

            # Range
            if printed_start:
                try:
                    start_val = int(printed_start)
                except ValueError:
                    doc.close()
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    return JSONResponse(status_code=400, content={"error": "printed_start must be an integer."})
            else:
                start_val = None

            if printed_end:
                try:
                    end_val = int(printed_end)
                except ValueError:
                    doc.close()
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    return JSONResponse(status_code=400, content={"error": "printed_end must be an integer."})
            else:
                end_val = None

            if start_val is not None and end_val is not None:
                if end_val < start_val:
                    doc.close()
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    return JSONResponse(status_code=400, content={"error": "printed_end cannot be less than printed_start."})
                for n in range(start_val, end_val + 1):
                    desired_numbers.add(n)
            elif start_val is not None and end_val is None:
                desired_numbers.add(start_val)
            elif start_val is None and end_val is not None:
                desired_numbers.add(end_val)

            # Specific list
            if printed_specific:
                tokens = [t.strip() for t in printed_specific.replace(";", ",").split(",")]
                for t in tokens:
                    if not t:
                        continue
                    if t.isdigit():
                        desired_numbers.add(int(t))

            if not desired_numbers:
                doc.close()
                shutil.rmtree(tmp_dir, ignore_errors=True)
                return JSONResponse(
                    status_code=400,
                    content={"error": "No valid printed pages provided. Please enter a range, specific pages, or both."},
                )

            # Build page number map for entire PDF
            page_numbers = build_page_number_map(doc)

            # Map printed number -> list of PDF indices
            printed_to_pdf = {}
            for idx, num in enumerate(page_numbers):
                if num is None:
                    continue
                printed_to_pdf.setdefault(num, []).append(idx)

            selected_pdf_indices = set()
            missing_printed = []

            for num in sorted(desired_numbers):
                idxs = printed_to_pdf.get(num)
                if not idxs:
                    missing_printed.append(num)
                else:
                    for i in idxs:
                        selected_pdf_indices.add(i)

            if not selected_pdf_indices:
                doc.close()
                shutil.rmtree(tmp_dir, ignore_errors=True)
                return JSONResponse(
                    status_code=400,
                    content={"error": f"None of the requested printed pages were found in this PDF: {sorted(list(desired_numbers))}"},
                )

            # Export selected pages at high DPI
            for page_index in sorted(selected_pdf_indices):
                page = doc.load_page(page_index)

                zoom = 300 / 72.0
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat, alpha=False)

                img_data = pix.tobytes("png")
                img = Image.open(io.BytesIO(img_data))

                printed_num = page_numbers[page_index]
                if printed_num is None:
                    # Extremely rare fallback: use PDF index+1
                    printed_num = page_index + 1

                base_name = f"{printed_num}"
                out_path = os.path.join(output_dir, base_name + ".png")

                # If multiple pages share same printed number, add suffix
                if os.path.exists(out_path):
                    suffix = 2
                    while os.path.exists(os.path.join(output_dir, f"{base_name}_{suffix}.png")):
                        suffix += 1
                    out_path = os.path.join(output_dir, f"{base_name}_{suffix}.png")

                img.save(out_path, format="PNG")

            # If some requested printed pages weren't found, include that info in error?
            # For now we just ignore; you can switch to error if you prefer strict behavior.
            if missing_printed:
                # Log only; not breaking the download.
                print(f"Warning: Requested printed pages not found in PDF: {missing_printed}")

        doc.close()

        # Create ZIP archive of the output directory
        zip_path = os.path.join(tmp_dir, "result.zip")
        root_out = os.path.join(tmp_dir, "out")
        shutil.make_archive(zip_path.replace(".zip", ""), "zip", root_out)

        filename_safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in subfolder)
        headers = {"Content-Disposition": f'attachment; filename="{filename_safe}.zip"'}

        return FileResponse(zip_path, media_type="application/zip", headers=headers)

    except Exception as e:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return JSONResponse(status_code=500, content={"error": f"Internal error: {e}"})
