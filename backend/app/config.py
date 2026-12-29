from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "DeepTrace AI"
    max_upload_mb: int = 100
    max_video_seconds: int = 300
    video_sample_fps: float = 1.0
    video_max_frames: int = 120

    # Model loading is opt-in. The API remains lightweight until a reviewed
    # model ID and its exact class labels are configured on the inference host.
    image_model_id: str | None = None
    image_model_revision: str | None = None
    image_real_label: str = "real"
    image_manipulated_label: str = "fake"
    image_min_score: float = 0.55
    image_device: int = -1

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
