from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import subprocess

app = FastAPI()

class OllamaRequest(BaseModel):
    model_name: str
    prompt: str

@app.get("/health")
def health_check():
    return {"status": "ok"}

def ensure_model_downloaded(model_name: str):
    # Run Ollama CLI command to download the model if not present
    # (Adjust depending on Ollama’s exact CLI commands for model management)
    try:
        subprocess.run(
            ["ollama", "pull", model_name],
            capture_output=True,
            text=True,
            check=True
        )
    except subprocess.CalledProcessError as e:
        raise HTTPException(status_code=500, detail=f"Error downloading model '{model_name}': {e.stderr}")

@app.post("/run-ollama")
def run_ollama(request: OllamaRequest):
    try:
        ensure_model_downloaded(request.model_name)
        
        result = subprocess.run(
            ["ollama", "run", request.model_name, "--quiet", "--prompt", request.prompt],
            capture_output=True,
            text=True,
            check=True
        )
        output_text = result.stdout.strip()
        return {"response": output_text}
    except subprocess.CalledProcessError as e:
        raise HTTPException(status_code=500, detail=f"Ollama command failed: {e.stderr}")
