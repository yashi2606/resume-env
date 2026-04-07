import os
import json
from openai import OpenAI
from env.environment import ResumeEnv

# ---------------- CONFIG ----------------
API_BASE_URL = os.getenv("API_BASE_URL", "https://api-inference.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "HuggingFaceH4/zephyr-7b-beta")
HF_TOKEN = os.getenv("HF_TOKEN")

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=HF_TOKEN
)

# ---------------- LLM FUNCTION ----------------
def get_action_from_llm(jd, resumes):
    prompt = f"""
You are a hiring assistant.

Job Description:
{jd}

Resumes:
{json.dumps(resumes)}

Return ONLY JSON like:
{{"shortlist": [1,2]}}
"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )

        output = response.choices[0].message.content.strip()

        # safe split (fix broken newline issue)
        if "```" in output:
            output = output.split("```")[1]

        return json.loads(output)

    except Exception as e:
        # fallback (safe)
        shortlisted = []

        for r in resumes:
            if "Python" in r.get("skills", []):
                shortlisted.append(r["id"])

        return {
            "shortlist": shortlisted,
            "reason": f"fallback: {str(e)}"
        }

# ---------------- RUN TASK ----------------
def run_task(task):
    env = ResumeEnv(task)
    obs = env.reset()

    print(f"[START] task={task} env=resume-env model={MODEL_NAME}")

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

        print(f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()}")

    score = sum(rewards) / len(rewards) if rewards else 0
    success = score > 0.5

    print(f"[END] success={success} steps={step} score={score:.2f}")

# ---------------- MAIN ----------------
if __name__ == "__main__":
    for task in ["easy", "medium", "hard"]:
        run_task(task)