"""
main.py

FastAPI wrapper around analysis_service.py (which wraps phonation_analyzer.py).

Endpoints:
  GET  /health                  -> liveness check for deployment platforms
  POST /analyze                 -> upload a .wav recording, get back this
                                    session's phonation metrics
  POST /analyze-with-baseline    -> same, plus a personal-trend comparison
                                    against a baseline you supply

STATELESS BY DESIGN: this service does not store recordings or metrics. Your
app (FlutterFlow + its own database) owns the user's session history and
should pass the relevant rolling baseline back in when a trend comparison is
wanted. Avoids taking on responsibility for storing sensitive audio/health
data before you've designed retention/encryption policy for that properly.

TO RUN LOCALLY:
    pip install fastapi uvicorn python-multipart
    uvicorn main:app --reload
Then visit http://127.0.0.1:8000/docs for an interactive test page.
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from analysis_service import (
    analyze_upload,
    analyze_upload_with_baseline,
    ValidationError,
    AnalysisError,
)

app = FastAPI(
    title="Phonation Analyzer API",
    description=(
        "Prototype speech-routine analysis endpoint. Produces descriptive "
        "acoustic metrics for personal trend-tracking. This is NOT a "
        "diagnostic tool, does not score fluency, and makes no clinical claims."
    ),
    version="0.1.0",
)

# Permissive CORS for prototyping — restrict allow_origins to your real app
# domain before any public/production deployment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    """Upload a .wav recording, get back this session's raw phonation metrics.
    No pass/fail scoring — just the numbers for this one session."""
    contents = await file.read()
    try:
        return analyze_upload(file.filename, contents)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except AnalysisError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/analyze-with-baseline")
async def analyze_with_baseline(
    file: UploadFile = File(...),
    baseline: str = Form(
        ...,
        description=(
            'JSON string of the caller\'s rolling baseline, e.g. '
            '\'{"mean_pi_ms": 210.5, "pct_short_pis": 65.0, "mean_onset_rise_ms": 42.0}\''
        ),
    ),
):
    """Same as /analyze, plus a trend comparison against a baseline you supply
    (e.g. the user's own rolling 7-session average). Response is framed as
    percent change from the user's own history, never a grade."""
    contents = await file.read()
    try:
        return analyze_upload_with_baseline(file.filename, contents, baseline)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except AnalysisError as e:
        raise HTTPException(status_code=422, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
