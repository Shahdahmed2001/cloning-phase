from pydantic_settings import BaseSettings, SettingsConfigDict

class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8")
    #======================== APP Info =========================#
    APP_NAME:str
    APP_VERSION:str

    #======================== LLM Configuration ================#
    # Mode:
    LLM_MODE:str=None

    OPEN_AI_BASE_URL:str=None
    OLLAMA_BASE_URL:str=None
    GROQ_BASE_URL:str=None
    
    # Provider:
    LLM_PROVIDER:str=None
 

    # API Keys:
    OPENAI_API_KEY:str=None
    CLAUDE_API_KEY:str=None
    GEMINI_API_KEY:str=None
    COHERE_API_KEY:str=None
    OLLAMA_API_KEY:str=None
    
    #  Model IDs:

    OPENAI_MODEL_ID:str=None
    CLAUDE_MODEL_ID:str=None
    GEMINI_MODEL_ID:str=None
    COHERE_MODEL_ID:str=None
    OLLAMA_MODEL_ID:str=None
    
    # parameters:
    MAX_TOKENS:int=None
    TEMPERATURE:float=None
    #======================== TTS Configuration ================#
    TTS_BACKBONE:str=None
    TTS_CODEC:str=None
    TTS_DEVICE:str=None
    TTS_CODEC_DEVICE:str=None
    TTS_STREAMING_OVERLAP_FRAMES:int=None
    TTS_STREAMING_FRAMES_PER_CHUNK:int=None
    TTS_STREAMING_LOOKFORWARD:int=None
    TTS_STREAMING_LOOKBACK:int=None
    TTS_FRAMES_PER_BUFFER:int=None

def get_config()->Config:
    return Config()