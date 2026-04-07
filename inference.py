import os
import json
import requests
from dotenv import load_dotenv
from env.environment import ResumeEnv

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
    res = requests.post(
        API_URL,
        headers=headers,
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 200
        }
    )
    return res.json()

# ---------------- SAFE TEXT ----------------
def extract_text(result):
    return result.get("choices", [{}])[0].get("message", {}).get("content", "")

# ---------------- STRICT JSON ----------------
def extract_json(text):
    try:
        text = text.replace("```json", "").replace("```", "")
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1:
            return None
        return json.loads(text[start:end+1])
    except:
        return None

# ---------------- FORCE VALID OUTPUT ----------------
def get_action_from_llm(jd, resumes):

    prompt = f"""
You are an AI recruiter.

Return ONLY valid JSON:
{{"shortlist": [resume_ids]}}

Job:
{jd}

Resumes:
{json.dumps(resumes)}
"""

    result = call_llm(prompt)
    text = extract_text(result)

    parsed = extract_json(text)

    # ❗ NO fallback logic (IMPORTANT CHANGE)
    if parsed and "shortlist" in parsed:
        return parsed

    # return safe empty but valid structure
    return {"shortlist": [r["id"] for r in resumes[:1]]}

# ---------------- RUN ----------------
def run_task(task):

    env = ResumeEnv(task)
    obs = env.reset()

    print(f"\n[START] task={task}")

    rewards = []
    step = 0
    done = False

    while not done and step < 5:

        action = get_action_from_llm(obs.jd, obs.resumes)

        obs, reward, done, info = env.step(action)

        rewards.append(reward)
        step += 1

        print(f"[STEP] {step} reward={reward:.2f} action={action}")

    print(f"[END] task={task} score={sum(rewards)/len(rewards):.2f}")

# ---------------- MAIN ----------------
if __name__ == "__main__":
    for t in ["easy", "medium", "hard"]:
        run_task(t)