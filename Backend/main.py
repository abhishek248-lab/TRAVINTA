import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI
from Database.database import create_db_and_tables
from Backend.login.auth import router
from Backend.home_page.api import router1


@asynccontextmanager
async def lifespan(app):
    await create_db_and_tables()
    yield


app = FastAPI(
    title="Travel Assistant",
    version="1.0.0",
    lifespan=lifespan
)
app.include_router(router)
app.include_router(router1)


if __name__ == "__main__":
    uvicorn.run("Backend.main:app", host="localhost", port=8000, reload=True)