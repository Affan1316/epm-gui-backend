"""
EPM GUI — FastAPI Backend

Serves the analytical engine and the static frontend.
All process mining logic is delegated to the service modules
which implement the exact thesis methodology.
"""
import os
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from services.ingestion import IngestionService
from services.discovery import DiscoveryService
from services.conformance import ConformanceService
from services.performance import PerformanceService
from services.prediction import PredictionService

app = FastAPI(title="EPM Process Mining Tool")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Global state — holds the processed data for the current session
state = {
    "ingestion": None,   # IngestionService instance after Phase 1
    "phase1_done": False,
}

# Service singletons
discovery_svc = DiscoveryService()
conformance_svc = ConformanceService()
performance_svc = PerformanceService()
prediction_svc = PredictionService()

UPLOAD_DIR = Path(__file__).parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)


def save_upload(upload: UploadFile, name: str) -> Path:
    """Save an uploaded file to disk and return the path."""
    dest = UPLOAD_DIR / name
    with open(dest, "wb") as f:
        shutil.copyfileobj(upload.file, f)
    return dest


# ─── Phase 1: Data Ingestion ───────────────────────────────────────

@app.post("/api/phase1/ingest")
async def phase1_ingest(
    events: UploadFile = File(...),
    demographics: UploadFile = File(...),
    results: UploadFile = File(...),
):
    """Upload the 3 Excel files and run the full Phase 1 pipeline."""
    try:
        events_path = save_upload(events, "events.xlsx")
        demo_path = save_upload(demographics, "demographics.xlsx")
        results_path = save_upload(results, "results.xlsx")

        svc = IngestionService()
        stats = svc.load_and_process(str(events_path), str(demo_path), str(results_path))

        state["ingestion"] = svc
        state["phase1_done"] = True

        return {"status": "ok", "stats": stats}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ─── Phase 2: Exploratory Analysis ─────────────────────────────────

@app.get("/api/phase2/metrics")
def phase2_metrics():
    """Get basic log metrics from the compressed log."""
    _require_phase1()
    svc = state["ingestion"]
    return discovery_svc.get_basic_metrics(svc.compressed_log)


@app.get("/api/phase2/variants")
def phase2_variants():
    """Get variant analysis results."""
    _require_phase1()
    svc = state["ingestion"]
    return discovery_svc.get_variant_analysis(svc.compressed_log)


# ─── Phase 3: Process Discovery ────────────────────────────────────

@app.get("/api/phase3/dfg")
def phase3_dfg(threshold: float = Query(0.85, ge=0.1, le=1.0)):
    """Build the Frequency-Filtered DFG. Threshold = cumulative volume %."""
    _require_phase1()
    svc = state["ingestion"]
    return discovery_svc.build_dfg(svc.compressed_log, volume_threshold=threshold)


@app.get("/api/phase3/segmented")
def phase3_segmented(threshold: float = Query(0.015, ge=0.001, le=0.1)):
    """Segmented discovery — High vs Low achievers with relative frequency filter."""
    _require_phase1()
    svc = state["ingestion"]
    return discovery_svc.segmented_discovery(svc.compressed_log, min_pct_threshold=threshold)


# ─── Phase 4: Conformance Checking ─────────────────────────────────

@app.get("/api/phase4/conformance")
def phase4_conformance(random_state: int = Query(42)):
    """Run declarative conformance checking with train/test split."""
    _require_phase1()
    svc = state["ingestion"]
    return conformance_svc.run_conformance(
        svc.compressed_log, svc.results, random_state=random_state
    )


# ─── Phase 5: Performance Analysis ─────────────────────────────────

@app.get("/api/phase5/temporal")
def phase5_temporal():
    """Temporal bottleneck analysis — Instructions to Assignment gap."""
    _require_phase1()
    svc = state["ingestion"]
    return performance_svc.temporal_analysis(svc.extended_log)


@app.get("/api/phase5/demographics")
def phase5_demographics():
    """Demographic engagement analysis."""
    _require_phase1()
    svc = state["ingestion"]
    return performance_svc.demographic_analysis(svc.compressed_log)


@app.get("/api/phase5/timeline")
def phase5_timeline():
    """Daily engagement timeline by AchievingGroup."""
    _require_phase1()
    svc = state["ingestion"]
    return performance_svc.engagement_timeline(svc.extended_log)


# ─── Phase 6: Predictive Model ─────────────────────────────────────

@app.get("/api/phase6/predict")
def phase6_predict(days: int = Query(14, ge=1, le=90)):
    """Train early warning model on first N days of data."""
    _require_phase1()
    svc = state["ingestion"]
    return prediction_svc.train_early_warning(
        svc.extended_log, svc.results, n_days=days
    )


# ─── Helpers ────────────────────────────────────────────────────────

def _require_phase1():
    if not state["phase1_done"]:
        raise HTTPException(status_code=400, detail="Phase 1 not completed. Upload data first.")


# ─── Serve Frontend ────────────────────────────────────────────────

static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)


@app.get("/")
def serve_index():
    index = static_dir / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "Frontend not found. Place index.html in static/"}
