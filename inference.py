import os
import json
import re
import requests
from dotenv import load_dotenv
from env.environment import ResumeEnv

# ---------------- LOAD ENV ----------------
load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
MODEL_NAME = os.getenv("MODEL_NAME", "HuggingFaceH4/zephyr-7b-beta")

API_URL = f"https://api-inference.huggingface.co/models/{MODEL_NAME}"

# ---------------- HEADERS ----------------
headers = {
    "Authorization": f"Bearer {HF_TOKEN}"
}

# ---------------- CALL LLM ----------------
def call_llm(prompt):
    response = requests.post(
        API_URL,
        headers=headers,
        json={
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 200,
                "temperature": 0
            }
        }
    )
    return response.json()

# ---------------- EXTRACT JSON ----------------
def extract_json(text):
    text = str(text)

    # try to find JSON block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except:
            pass

    return None

# ---------------- LLM ACTION ----------------
def get_action_from_llm(jd, resumes):

    prompt = f"""
You are a hiring assistant.

Job Description:
{jd}

Resumes:
{json.dumps(resumes)}

Return ONLY valid JSON like:
{{"shortlist": [1, 2]}}
"""

    try:
        result = call_llm(prompt)

        # HF format handling
        if isinstance(result, list) and "generated_text" in result[0]:
            text = result[0]["generated_text"]
        else:
            text = result

        parsed = extract_json(text)

        if parsed:
            return parsed

        raise Exception("No valid JSON")

    except Exception as e:
        # fallback logic
        shortlisted = []
        for r in resumes:
            if "Python" in r.get("skills", []):
                shortlisted.append(r["id"])

        return {
            "shortlist": shortlisted,
            "reason": str(e)
        }

# ---------------- RUN ENV ----------------
def run_task(task):

    env = ResumeEnv(task)
    obs = env.reset()

    print(f"\n[START] task={task}")

    rewards = []
    step = 0
    done = False

    while not done and step < 5:

        jd = obs.jd
        resumes = obs.resumes

        action = get_action_from_llm(jd, resumes)

        obs, reward, done, info = env.step(action)

        rewards.append(reward)
        step += 1

        print(f"[STEP] {step} reward={reward:.2f} action={action}")

    score = sum(rewards) / len(rewards) if rewards else 0

    print(f"[END] task={task} score={score:.2f}")

# ---------------- MAIN ----------------
if __name__ == "__main__":
    for task in ["easy", "medium", "hard"]:
        run_task(task)