📘 PDF Textbook Page Extractor



FastAPI + OCR + High-Resolution Image Conversion

Extract textbook pages as PNG images using printed page numbers, not PDF index numbers.



This tool solves the problem of converting large academic PDFs (400–1500+ pages) into accurately named images that match the printed textbook pagination — even when PDF page numbering does not.



Used for:



Content writing



Educational localization workflows



Large textbook image extraction



Automated batch page extraction via Make.com



🚀 Features Overview

✔ PDF → High-resolution PNG (300 DPI)



Each selected page is rendered as a clean PNG file.



✔ Extract by printed textbook page numbers



OCR detects printed page numbers from:



top-left



top-right



bottom-left



bottom-right



✔ Two modes:

1\. PDF Mode



Select raw PDF pages (start\_page → end\_page)



2\. Printed Mode (OCR)



Select printed pages:



Range: 574–580



Specific: 574, 576, 580



✔ High-quality ZIP output



Returned to user or Make.com as FileResponse.



📁 Project Structure

pdf-textbook-page-images/

│

├── main.py               # FastAPI backend with OCR + PDF logic

├── requirements.txt      # Python dependencies

├── README.md             # This documentation

├── .gitignore            # Excluded files for GitHub

│

└── (auto-generated temporary folders)

&nbsp;   ├── pdf2img\_\*

&nbsp;   ├── out/

&nbsp;   └── temp/



🛠 Installation (Local Development)

1\. Create a Conda environment

conda create -n pdfapp python=3.10 -y

conda activate pdfapp



2\. Install dependencies

pip install -r requirements.txt



3\. Run the FastAPI server

uvicorn main:app --reload





Open the interface:



👉 http://127.0.0.1:8000/



🌐 Exposing Locally for Make.com (ngrok method)



Make.com cannot call your local URL (127.0.0.1).

Use ngrok to expose your FastAPI app to the internet.



Step 1 — Install ngrok



Download from: https://ngrok.com/download



Extract to:



C:\\Users\\gorte\\ngrok\\



Step 2 — Add ngrok auth-token

ngrok config add-authtoken YOUR\_TOKEN\_HERE



Step 3 — Start the tunnel



With FastAPI already running on port 8000:



Open a NEW terminal and run:



C:\\Users\\gorte\\ngrok\\ngrok.exe http 8000





You will see:



Forwarding  https://abc123.ngrok.app  ->  http://localhost:8000





The public URL:



https://abc123.ngrok.app/





is now accessible anywhere — including Make.com.



🔗 Make.com Integration Guide

Step 1 — Create a new scenario



Use Manual Trigger (for testing).



Step 2 — Add “HTTP → Make a Request” Module

URL:

https://abc123.ngrok.app/convert





(Replace with your ngrok URL)



Method:

POST



Body Type:

multipart/form-data



Required fields for PRINTED MODE:

Key	Type	Value

pdf	File	Attach or map the PDF

subfolder	Text	e.g., “Ear Anatomy 574–580”

page\_mode	Text	printed

printed\_start	Text	574

printed\_end	Text	580

printed\_specific	Text	(optional) “574, 576, 580”

Response:



A .zip file containing all extracted pages



Available as binary output in Make



You can upload it, email it, save it, etc.



☁️ Deployment to Render (optional, production)



For a permanent online URL (no PC needed):



Create GitHub repo



Push this project



Go to https://render.com



Create new Web Service



Use:



Start command:



uvicorn main:app --host 0.0.0.0 --port $PORT





Render provides:



https://your-app.onrender.com/



🐞 Troubleshooting

“Invalid page range”



Missing printed\_start/printed\_end



Wrong page\_mode



OCR failed to detect page number



Some pages require corner cropping



Your script already scans 4 corners



ngrok URL changes



Free plan changes every run.

Paid plan gives permanent domain.



📦 Future Enhancements



GPU OCR



Auto-upload ZIP to Drive



Asynchronous background jobs



Preference saving



User accounts



🏁 END OF README.md

