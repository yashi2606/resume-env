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

    def step(self, action):
        reward = grade(action, self.task["correct"])

        if reward == 1.0:
            self.done = True

        return {
            "jd": self.task["jd"],
            "resumes": self.task["resumes"]
        }, reward, self.done, {}

    def state(self):
        return self.task