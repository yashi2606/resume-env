from env.tasks import TASKS
from env.grader import grade

class ResumeEnv:
    def __init__(self, task_name="easy"):
        self.task_name = task_name
        self.task = TASKS[task_name]
        self.done = False

    def reset(self):
        self.done = False
        return {
            "jd": self.task["jd"],
            "resumes": self.task["resumes"]
        }

    import json

    def step(self, action_str):
        try:
            action = json.loads(action_str)
            shortlisted = action.get("shortlist", [])
    
            correct = self.current_task["correct"]
    
            if set(shortlisted) == set(correct):
                reward = 1.0
                done = True
            elif any(x in correct for x in shortlisted):
                reward = 0.5
                done = False
            else:
                reward = 0.0
                done = False
    
            return self._get_obs(), reward, done, {}

    except Exception as e:
        return self._get_obs(), 0.0, False, {"error": str(e)}

    def state(self):
        return self.task