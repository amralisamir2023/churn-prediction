from typing import Annotated, Literal
from pydantic import BaseModel, Field

YesNo = Literal["yes", "no"]
Rating = Annotated[int, Field(ge=1, le=4)]


class Employee(BaseModel):
    """Input schema validating all 19 employee features before prediction."""

    businesstravel: Literal["non-travel", "travel_rarely", "travel_frequently"]
    department: Literal["sales", "research_development", "human_resources"]
    educationfield: Literal[
        "life_sciences",
        "medical",
        "marketing",
        "technical_degree",
        "human_resources",
        "other",
    ]
    gender: Literal["female", "male"]
    jobrole: Literal[
        "healthcare_representative",
        "human_resources",
        "laboratory_technician",
        "manager",
        "manufacturing_director",
        "research_director",
        "research_scientist",
        "sales_executive",
        "sales_representative",
    ]
    maritalstatus: Literal["single", "married", "divorced"]
    overtime: YesNo
    age: int = Field(ge=18, le=70)
    distancefromhome: int = Field(ge=0)
    joblevel: int = Field(ge=1, le=5)
    monthlyincome: float = Field(gt=0)
    numcompaniesworked: int = Field(ge=0)
    stockoptionlevel: int = Field(ge=0, le=3)
    totalworkingyears: int = Field(ge=0)
    yearsatcompany: int = Field(ge=0)
    yearssincelastpromotion: int = Field(ge=0)
    environmentsatisfaction: Rating
    jobsatisfaction: Rating
    worklifebalance: Rating


class Prediction(BaseModel):
    """Output schema returned by the FastAPI /predict endpoint."""

    churn_probability: float
    churn: bool
