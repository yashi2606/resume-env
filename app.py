from fastapi import FastAPI
import subprocess

app = FastAPI()

@app.get("/")
def run_env():
    output = subprocess.check_output(["python", "inference.py"]).decode()
    return {"output": output}