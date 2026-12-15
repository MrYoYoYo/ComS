# ComS
A tool for detecting visual defects in web pages by comparing UI components and their layout relationships across different screen sizes.

## Development setup

The backend is a small FastAPI application. Python 3.10+ and Node.js 18+ are required.

1. Create and activate a virtual environment, then install the Python dependencies:

   ```sh
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   python -m playwright install chromium
   ```

2. Install the Chrome DevTools Recorder replay CLI:

   ```sh
   npm install
   ```

## Run the backend

From the repository root, start the development server:

```sh
uvicorn backend.app.main:app --reload
```

The health endpoint is available at <http://127.0.0.1:8000/health>, and the interactive API documentation is at <http://127.0.0.1:8000/docs>.

## Capture a screenshot

`backend.app.browser.capture_screenshot` uses Playwright's installed Chromium browser and saves a full-page screenshot:

```sh
python -c "import asyncio; from backend.app.browser import capture_screenshot; asyncio.run(capture_screenshot('https://example.com', 'artifacts/example.png'))"
```

## Record and replay browser flows

Use Chrome's DevTools Recorder panel to record a user flow and export it as a JSON recording. Save the exported file under `recordings/`, then replay it from the repository root:

```sh
npm run replay -- recordings/example.json
```

The Python dependencies include `opencv-python-headless` for future image-processing work. Visual detection algorithms are not implemented yet.
