from pathlib import Path
from io import BytesIO
from fastapi import APIRouter,File,HTTPException,UploadFile
from backend.app.config import settings
from backend.app.schemas import AnalysisResponse,EvidenceFrame
from backend.app.services.detector import detector
from backend.app.services.media import IMAGE_EXTENSIONS,VIDEO_EXTENSIONS,MediaValidationError,sample_video_frames,validate_image,write_upload_to_temp

router=APIRouter(prefix="/api/v1/analyze",tags=["analysis"])

async def read_limited(file: UploadFile) -> bytes:
    limit=settings.max_upload_mb*1024*1024; data=await file.read(limit+1)
    if len(data)>limit: raise HTTPException(status_code=413,detail=f"File exceeds {settings.max_upload_mb} MB.")
    if not data: raise HTTPException(status_code=400,detail="Uploaded file is empty.")
    return data

@router.post("/image",response_model=AnalysisResponse)
async def analyze_image(file: UploadFile=File(...)):
    suffix=Path(file.filename or "").suffix.lower()
    if suffix not in IMAGE_EXTENSIONS: raise HTTPException(status_code=415,detail="Supported image formats: JPG, PNG, WEBP.")
    try: width,height=validate_image(BytesIO(await read_limited(file)))
    except MediaValidationError as exc: raise HTTPException(status_code=422,detail=str(exc)) from exc
    result=detector.predict_image({"width":width,"height":height})
    return AnalysisResponse(status=result.status,media_type="image",message="Image validated. A trained detector is not configured yet.",limitations=["File validation is not an authenticity assessment.","No prediction is available until a detector is trained and evaluated."])

@router.post("/video",response_model=AnalysisResponse)
async def analyze_video(file: UploadFile=File(...)):
    suffix=Path(file.filename or "").suffix.lower()
    if suffix not in VIDEO_EXTENSIONS: raise HTTPException(status_code=415,detail="Supported video formats: MP4, MOV, AVI, MKV.")
    temporary=write_upload_to_temp(await read_limited(file),suffix)
    try: frames=sample_video_frames(temporary,settings.video_sample_fps,settings.video_max_frames,settings.max_video_seconds)
    except MediaValidationError as exc: raise HTTPException(status_code=422,detail=str(exc)) from exc
    finally: temporary.unlink(missing_ok=True)
    evidence=[EvidenceFrame(timestamp_seconds=timestamp,frame_index=index) for index,(timestamp,_) in enumerate(frames)]
    return AnalysisResponse(status="model_not_configured",media_type="video",message=f"Video decoded and {len(frames)} frames sampled. A trained detector is not configured yet.",evidence=evidence,limitations=["Sampled frames have not been analysed.","No authenticity prediction is available until detectors are validated."])
