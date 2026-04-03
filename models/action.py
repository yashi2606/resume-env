from pydantic import BaseModel
from typing import List

class Action(BaseModel):
    shortlist: List[int]
    reason: str = ""