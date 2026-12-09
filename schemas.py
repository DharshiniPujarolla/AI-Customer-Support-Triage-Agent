
from pydantic import BaseModel, Field
from typing import Literal

class ClassificationResult(BaseModel):
    category: Literal["URGENT", "NORMAL", "LOW", "SPAM"]
    reason: str = Field(min_length=1)
