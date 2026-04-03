from pydantic import BaseModel
from typing import List, Dict

class Observation(BaseModel):
    jd: str
    resumes: List[Dict]