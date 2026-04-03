from env.tasks import tasks
from models.observation import Observation
from models.action import Action

class ResumeEnv:
    def __init__(self, task_name="easy"):
        self.task = tasks[task_name]
        self.done = False

    def reset(self):
        self.done = False
        return Observation(
            jd=self.task["jd"],
            resumes=self.task["resumes"]
        ).dict()

    def step(self, action_dict):
        action = Action(**action_dict)

        reward = 0

        # ✅ correct shortlist check
        if action.shortlist == self.task["answer"]:
            reward += 0.6
            self.done = True
        else:
            self.done = False

        # ✅ explanation reward
        if action.reason:
            reward += 0.2

        # ✅ good explanation length
        if len(action.reason) > 20:
            reward += 0.2

        return {
            "jd": self.task["jd"],
            "resumes": self.task["resumes"]
        }, reward, self.done, {}

    def state(self):
        return self.task