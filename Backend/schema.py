from pydantic import BaseModel, EmailStr, Field

class LoginRequest(BaseModel):
    email: EmailStr
    password: str

class addNewUser(BaseModel):
    full_name : str
    email : EmailStr
    password : str
    phone_number : str

class userRequest(BaseModel):
    user_prompt : str
    token : str
    thread_id : str

class travel_search_input(BaseModel):
    source: str = Field(min_length=2, max_length=100)
    destination: str = Field(min_length=2, max_length=100)
    travel_date: str
    token: str
    thread_id: str
    