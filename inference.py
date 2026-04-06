import os
import json
from openai import OpenAI
from env.environment import ResumeEnv

# ENV VARIABLES
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-7B-Instruct")
API_KEY = os.getenv("HF_TOKEN")

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=API_KEY,
)

# ---------------- LLM FUNCTION ----------------
def get_action_from_llm(jd, resumes):
    prompt = f"""
You are a hiring assistant.

Job Description: {jd}
Resumes: {resumes}

Return ONLY valid JSON:
{{
  "shortlist": [1],
  "reason": "why selected"
}}
"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )

        output = response.choices[0].message.content

        # try parsing JSON
        return json.loads(output)

    except Exception as e:
        # 🔥 fallback (VERY IMPORTANT)
        return {
            "shortlist": [1],
            "reason": "fallback due to API error"
        }

# ---------------- RUN TASK ----------------
def run_task(task):
    env = ResumeEnv(task)
    obs = env.reset()

    print(f"[START] task={task} env=resume_env model={MODEL_NAME}")

    rewards = []
    step = 0
    done = False

    while not done and step < 5:
        step += 1

        action = get_action_from_llm(obs.jd, obs.resumes)

        obs, reward, done, _ = env.step(action)

        rewards.append(f"{reward:.2f}")

        print(f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error=null")

    score = float(rewards[-1]) if rewards else 0.0
    success = "true" if done else "false"

    print(f"[END] success={success} steps={step} score={score:.2f} rewards={','.join(rewards)}")

# ---------------- MAIN ----------------
if __name__ == "__main__":
    for task in ["easy", "medium", "hard"]:
        run_task(task)