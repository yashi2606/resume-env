import os
import json
import requests
from dotenv import load_dotenv
from env.environment import ResumeEnv

# ---------------- LOAD ENV ----------------
load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
MODEL_NAME = os.getenv("MODEL_NAME", "HuggingFaceH4/zephyr-7b-beta")

API_URL = "https://router.huggingface.co/v1/chat/completions"

headers = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json"
}

# ---------------- CALL LLM ----------------
def call_llm(prompt):
    try:
        response = requests.post(
            API_URL,
            headers=headers,
            json={
                "model": MODEL_NAME,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0,
                "max_tokens": 200
            }
        )
        return response.json()
    except:
        return {"error": "API call failed"}

# ---------------- EXTRACT TEXT ----------------
def extract_text(result):
    try:
        return result["choices"][0]["message"]["content"]
    except:
        return str(result)

# ---------------- STRICT JSON PARSER ----------------
def extract_json(text):
    try:
        text = text.replace("```json", "").replace("```", "")
        start = text.find("{")
        end = text.rfind("}")

        if start == -1 or end == -1:
            return None

        clean = text[start:end+1]
        return json.loads(clean)

    except:
        return None

# ---------------- LLM DECISION ----------------
def get_action_from_llm(jd, resumes):

    prompt = f"""
Return ONLY valid JSON.
No explanation, no markdown.

Format:
{{"shortlist": [ids]}}

Job:
{jd}

Resumes:
{json.dumps(resumes)}
"""

    try:
        result = call_llm(prompt)
        text = extract_text(result)

        parsed = extract_json(text)

        if parsed:
            return parsed

        # fallback
        raise Exception("Invalid JSON output")

    except Exception as e:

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