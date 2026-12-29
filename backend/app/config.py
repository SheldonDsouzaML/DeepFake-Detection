from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "DeepTrace AI"
    max_upload_mb: int = Field(default=100, ge=1, le=1024)
    max_video_seconds: int = Field(default=300, ge=1, le=3600)
    video_sample_fps: float = Field(default=1.0, gt=0, le=10)
    video_max_frames: int = Field(default=120, ge=1, le=1000)
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Model loading is opt-in. The API remains lightweight until a reviewed
    # model ID and its exact class labels are configured on the inference host.
    image_detector_backend: str = "transformers"
    image_model_path: str | None = None
    image_model_id: str | None = None
    image_model_revision: str | None = None
    image_real_label: str = "real"
    image_manipulated_label: str = "fake"
    image_min_score: float = Field(default=0.55, ge=0, le=1)
    detectra_threshold: float = Field(default=0.65, ge=0, le=1)
    image_device: int = -1

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def allowed_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


settings = Settings()
