
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
from threading import Lock
from pydantic import BaseModel

app = FastAPI(title="Elderly Safe Mobile Bridge")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Development only
    allow_methods=["*"],
    allow_headers=["*"],
)

_state_lock = Lock()

monitoring_data = {
    "activity": "WAITING",
    "fall_detected": False,
    "temperature": "--",
    "humidity": "--",
    "pir": "WAITING",
    "connection": "DISCONNECTED",
    "last_updated": None
}
class MonitoringUpdate(BaseModel):
    activity: str = "WAITING"
    fall_detected: bool = False
    temperature: str = "--"
    humidity: str = "--"
    pir: str = "WAITING"
    connection: str = "DISCONNECTED"

def update_monitoring_data(data):
    """Called by unified_monitor.py to publish fresh readings."""
    with _state_lock:
        monitoring_data.update(data)
        monitoring_data["last_updated"] = datetime.now().isoformat()


@app.get("/")
def home():
    return {
        "message": "Elderly Safe Mobile Bridge is running"
    }


@app.get("/status")
def get_status():
    with _state_lock:
        return monitoring_data.copy()

@app.post("/update")
def update_status(data: MonitoringUpdate):
    update_monitoring_data(data.model_dump())

    return {
        "success": True,
        "message": "Monitoring data updated"
    }