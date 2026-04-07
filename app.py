from fastapi import FastAPI
import subprocess

app = FastAPI()

@app.get("/")
def run_env():
    try:
        output = subprocess.check_output(["python", "inference.py"]).decode()
        return {"output": output}
    except subprocess.CalledProcessError as e:
        return {
            "error": "inference.py crashed",
            "details": str(e)
        }