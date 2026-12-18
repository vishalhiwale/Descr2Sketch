
from __future__ import annotations
import copy, json, re, secrets, sys, threading, uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import traceback
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from PIL import Image

from fastapi import File, HTTPException, UploadFile
from app.voice_input import transcribe_audio

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.face_generator import FaceGenerator
from src.text.parser import TextAttributeParser
from src.text.correction_resolver import resolve_correction
from src.latent.gender_editor import detect_gender_presentation
from src.stylegan.sketch_renderer import render_pencil_sketch, render_pencil_sketch_baseline
from src.stylegan.region_preserver import preserve_nonface_regions
from src.latent.hair_editor import requested_hair_targets

OUT_ROOT = ROOT / "outputs" / "web_sessions"
OUT_ROOT.mkdir(parents=True, exist_ok=True)
WEB_ROOT = ROOT / "web"
app = FastAPI(title="FinalV Sketch Studio", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/web", StaticFiles(directory=str(WEB_ROOT)), name="web")

model = None
model_lock = threading.RLock()
sessions: dict[str, dict[str, Any]] = {}

class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=5, max_length=1200)
    seed: int | None = None
    steps: int = Field(default=30, ge=5, le=60)
    device: str = "cuda"

class EditRequest(BaseModel):
    instruction: str = Field(min_length=2, max_length=500)
    steps: int = Field(default=20, ge=5, le=50)

def get_model(device="cuda"):
    global model
    with model_lock:
        if model is None:
            model = FaceGenerator(ROOT, device=device)
        return model

def dump_json(path: Path, obj: Any):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

def serialize_session(s):
    return {
        "session_id": s["id"], "prompt": s["prompt"], "revision": s["revision"],
        "seed": s["seed"], "attributes": s["attributes"].to_dict(),
        "hair_attributes": s.get("hair_attributes", {}),
        "presentation_requested": s.get("presentation_requested"),
        "recognized": s.get("recognized", {}),
        "defaults_used": s.get("defaults_used", []),
        "photo_url": f"/api/files/{s['id']}/{s['photo_path'].name}",
        "sketch_url": f"/api/files/{s['id']}/{s['sketch_path'].name}",
        "baseline_sketch_url": f"/api/files/{s['id']}/{s['baseline_path'].name}",
        "metrics": s.get("metrics", {}),
        "history": [{"revision": h["revision"], "instruction": h["instruction"],
                     "changed": h.get("changed", [])} for h in s["history"]]
    }

def save_revision(s, photo, instruction, changed, metrics=None):
    s["revision"] += 1
    n = s["revision"]
    folder = s["folder"]
    photo = photo.convert("RGB")
    sketch = render_pencil_sketch(photo)
    baseline = render_pencil_sketch_baseline(photo)
    photo_path = folder / f"revision_{n:03d}_photo.png"
    sketch_path = folder / f"revision_{n:03d}_sketch.png"
    baseline_path = folder / f"revision_{n:03d}_sketch_baseline.png"
    photo.save(photo_path)
    sketch.save(sketch_path)
    baseline.save(baseline_path)
    s["photo"] = photo.copy()
    s["photo_path"], s["sketch_path"], s["baseline_path"] = photo_path, sketch_path, baseline_path
    s["metrics"] = metrics or {}
    s["history"].append({"revision": n, "instruction": instruction, "changed": changed,
                         "photo_path": str(photo_path), "sketch_path": str(sketch_path),
                         "metrics": s["metrics"]})
    dump_json(folder / "session.json", {
        "pipeline": "FinalV Web UI", "session_id": s["id"], "initial_prompt": s["prompt"],
        "seed": s["seed"], "latest_revision": n,
        "revisions": [{k:v for k,v in h.items() if k not in ("photo_path","sketch_path")} for h in s["history"]]
    })

@app.get("/")
def home():
    return FileResponse(WEB_ROOT / "index.html")

@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": model is not None,
            "root": str(ROOT), "device": str(model.device) if model else None}

@app.post("/api/generate")
def generate(req: GenerateRequest):
    with model_lock:
        try:
            facegen = get_model(req.device)
            parsed = TextAttributeParser().parse(req.prompt)
            gender = detect_gender_presentation(req.prompt)
            hair = parsed.hair_attributes or {}
            facial_request = None
            t = req.prompt.lower().replace("-", " ")
            if re.search(r"\b(clean shaven|no facial hair|without facial hair|remove (the )?(beard|mustache|moustache))\b", t):
                facial_request = "clean_shaven"
            elif re.search(r"\b(mustache|moustache|stubble|goatee|beard)\b", t):
                facial_request = "mustache" if re.search(r"\b(mustache|moustache)\b", t) else "beard"
            photo, details = facegen.generate_from_attributes(
                parsed.attributes, refine=True, refinement_steps=req.steps, return_details=True,
                gender_presentation=gender, gender_strength=0.75, seed=req.seed,
                initialization="random", conditioning_attributes=list(parsed.recognized.keys()),
                hair_attributes=hair, facial_hair_request=facial_request
            )
            sid = uuid.uuid4().hex[:12]
            folder = OUT_ROOT / sid
            folder.mkdir(parents=True, exist_ok=True)
            seed = details.get("seed")
            s = {
                "id": sid, "folder": folder, "prompt": req.prompt, "revision": 0,
                "seed": seed, "attributes": parsed.attributes, "hair_attributes": hair,
                "presentation_requested": gender,
                "recognized": parsed.recognized, "defaults_used": parsed.defaults_used,
                "latent": details["final_w_plus"].detach().clone().to(facegen.device),
                "initial_photo": photo.convert("RGB").copy(), "photo": photo.convert("RGB").copy(),
                "history": [], "snapshots": [], "metrics": {
                    "generation_seed": seed, "presentation_requested": gender,
                    "gender_edit": details.get("gender_edit"),
                    "hair_edit": details.get("hair_edit"), "hair_unsupported": details.get("hair_unsupported", [])
                }
            }
            s["snapshots"].append({"latent": s["latent"].clone(), "attributes": copy.deepcopy(s["attributes"]),
                                   "photo": s["photo"].copy(), "instruction": "Initial generation"})
            save_revision(s, photo, req.prompt, list(parsed.recognized.keys()), s["metrics"])
            sessions[sid] = s
            return serialize_session(s)
        except Exception as e:
            traceback.print_exc()
            raise HTTPException(
                status_code=500,
                detail=f"Generation failed: {type(e).__name__}: {e}"
            )

@app.post("/api/sessions/{sid}/edit")
def edit(sid: str, req: EditRequest):
    with model_lock:
        if sid not in sessions:
            raise HTTPException(404, "Session not found. Sessions are kept in memory while the API process is running.")
        s = sessions[sid]
        facegen = get_model()
        before_latent = s["latent"].detach().clone()
        before_photo = s["photo"].copy()
        old_attributes = s["attributes"]
        try:
            result = resolve_correction(old_attributes, req.instruction)
            new_attributes = result.attributes
            changed = list(result.changed)
            latent = before_latent.clone()
            morphology = [x for x in changed if x in new_attributes.to_dict()]
            if morphology:
                rr = facegen.refiner.refine(initial_w_plus=latent, target=new_attributes,
                                            steps=req.steps, optimize_attributes=morphology)
                latent = rr.w_plus.detach().clone().to(facegen.device)
            gender = result.gender_presentation or detect_gender_presentation(req.instruction)
            gender_metrics = None
            if gender:
                gr = facegen.apply_gender_presentation(latent, gender, strength=0.65, steps=24)
                latent = gr["w_plus"].detach().clone().to(facegen.device)
                gender_metrics = gr.get("metrics")
            lower = req.instruction.lower().replace("-", " ")
            facial_request = None
            if re.search(r"\b(clean shaven|no facial hair|without facial hair|remove (the )?(beard|mustache|moustache))\b", lower):
                facial_request = "clean_shaven"
            elif re.search(r"\b(mustache|moustache|stubble|goatee|beard)\b", lower):
                facial_request = "mustache" if re.search(r"\b(mustache|moustache)\b", lower) else "beard"
            facial_metrics = None
            if facial_request:
                fr = facegen.apply_facial_hair_request(latent, facial_request, steps=18)
                latent = fr["w_plus"].detach().clone().to(facegen.device)
                facial_metrics = fr.get("metrics")
            # Apply only classifier-supported hair controls; unsupported length/style stays reported.
            parsed_hair = TextAttributeParser().parse(req.instruction).hair_attributes or {}
            hair_targets, hair_unsupported = requested_hair_targets(parsed_hair)
            hair_metrics = None
            if hair_targets:
                hr = facegen.apply_hair_attributes(latent, hair_targets, steps=18)
                if hr.get("metrics", {}).get("accepted", True):
                    latent = hr["w_plus"].detach().clone().to(facegen.device)
                hair_metrics = hr.get("metrics")
            if not changed and not gender and not facial_request and not hair_targets:
                raise HTTPException(status_code=422, detail="I couldn't identify a supported edit. Try 'make the jaw narrower', 'make the chin wider', 'make it more masculine', or a supported hair descriptor.")
            generated = facegen.synthesizer.synthesize(latent)
            photo = preserve_nonface_regions(reference=s["initial_photo"], edited=generated,
                                             feather_px=max(12, round(generated.width * 0.018)))
            # Snapshot for Undo, then commit only after synthesis succeeds.
            s["snapshots"].append({"latent": before_latent, "attributes": copy.deepcopy(old_attributes),
                                   "photo": before_photo, "instruction": req.instruction})
            s["latent"] = latent
            s["attributes"] = new_attributes
            s["hair_attributes"] = {**s.get("hair_attributes", {}), **{k:v for k,v in parsed_hair.items() if v}}
            s["metrics"] = {"gender_edit": gender_metrics, "facial_hair_edit": facial_metrics,
                            "hair_edit": hair_metrics, "hair_unsupported": hair_unsupported,
                            "unsupported": result.unsupported, "messages": result.messages,
                            "changed_attributes": changed}
            save_revision(s, photo, req.instruction, changed, s["metrics"])
            return serialize_session(s)
        except HTTPException:
            raise
        except Exception as e:
            # Do not commit a failed edit; keep the old latent/photo.
            s["latent"], s["attributes"], s["photo"] = before_latent, old_attributes, before_photo
            raise HTTPException(status_code=500, detail=f"Edit failed; previous revision retained: {type(e).__name__}: {e}")

@app.post("/transcribe")
async def transcribe_voice(file: UploadFile = File(...)):
    allowed_types = {
        "audio/wav",
        "audio/x-wav",
        "audio/webm",
        "audio/ogg",
        "audio/mpeg",
        "audio/mp4",
        "audio/mp3",
    }

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail="Unsupported audio format.",
        )

    # Limit uploaded data to approximately 10 MB.
    audio_bytes = await file.read(10 * 1024 * 1024 + 1)

    if len(audio_bytes) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Audio file is too large.",
        )

    try:
        transcript = transcribe_audio(
            audio_bytes,
            file.filename or "voice_input.wav",
        )
        return {"text": transcript}

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    except Exception as exc:
        import logging
        logging.exception("Voice transcription failed")
        raise HTTPException(
            status_code=502,
            detail=f"Audio transcription failed: {type(exc).__name__}: {exc}",
        )
    
@app.post("/api/sessions/{sid}/undo")
def undo(sid: str):
    with model_lock:
        if sid not in sessions:
            raise HTTPException(404, "Session not found.")
        s = sessions[sid]
        if len(s["snapshots"]) <= 1:
            raise HTTPException(400, "There is no previous revision to undo.")
        snap = s["snapshots"].pop()
        # Current state is reverted to the state before the latest edit.
        s["latent"] = snap["latent"].detach().clone()
        s["attributes"] = copy.deepcopy(snap["attributes"])
        s["photo"] = snap["photo"].copy()
        save_revision(s, s["photo"], "Undo", ["undo"], {"undo": True})
        return serialize_session(s)

@app.get("/api/files/{sid}/{filename}")
def get_file(sid: str, filename: str):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", sid) or ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(400, "Invalid file path.")
    path = OUT_ROOT / sid / filename
    if not path.is_file():
        raise HTTPException(404, "File not found.")
    return FileResponse(path)
