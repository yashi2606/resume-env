from env.environment import ResumeEnv

def log_start(task, env, model):
    print(f"[START] task={task} env={env} model={model}")

def log_step(step, action, reward, done, error):
    error_val = error if error else "null"
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={error_val}")

def log_end(success, steps, rewards):
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} rewards={rewards_str}")


env = ResumeEnv("easy")

log_start("easy", "resume_env", "dummy-model")

obs = env.reset()
rewards = []

for step in range(1, 5):
    action = {"shortlist": [1], "reason": "Python matches job description"}

    obs, reward, done, _ = env.step(action)

    rewards.append(reward)

    log_step(step, action, reward, done, None)

    if done:
        break

log_end(done, step, rewards)
import time

while True:
    time.sleep(60)