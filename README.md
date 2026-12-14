# 🏠 Elderly Safe – AI & IoT-Based Smart Home Monitoring System

**Elderly Safe** is an intelligent elderly monitoring system that combines the Internet of Things (IoT), Artificial Intelligence, Computer Vision, and mobile application development to improve elderly safety and enable remote monitoring.

The system uses ESP32-based sensors to collect real-time environmental and movement data. A Python-based AI monitoring application uses OpenCV, MediaPipe, and Machine Learning to recognize human activities and detect potential fall incidents.

When a potential fall is detected, the system activates a buzzer and updates the FastAPI backend. Family members can monitor live sensor readings, activity status, and emergency information through an Android mobile application developed using React Native and Expo.

## ✨ Key Features

- **IoT Sensor Monitoring:** Real-time environmental and movement data collection using ESP32.
- **AI-Based Activity Recognition:** Human activity recognition using MediaPipe and Machine Learning.
- **Fall Detection:** Identification of potential fall incidents.
- **Emergency Alerts:** Local buzzer alerts and mobile in-app notifications.
- **Live Monitoring Dashboard:** Displays sensor readings and activity information.
- **Android Application:** Mobile dashboard developed using React Native and Expo.
- **Backend Integration:** FastAPI-based communication between the monitoring system and mobile application.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Microcontroller | ESP32 |
| Programming | Python, C/C++, JavaScript |
| Computer Vision | OpenCV, MediaPipe |
| Machine Learning | Scikit-learn, Random Forest |
| Backend | FastAPI, Uvicorn |
| Mobile Development | React Native, Expo |
| Notifications | Expo Notifications, Firebase FCM V1 |
| Development Tools | VS Code, Git, GitHub |

## 📱 Mobile Application

The Android application provides a family monitoring dashboard with:

- Current activity information.
- Temperature and humidity readings.
- Connection status.
- Emergency monitoring status.
- Notification functionality.

## 🔄 System Workflow

1. ESP32 collects sensor readings.
2. Python processes sensor and camera information.
3. AI models recognize human activities.
4. Fall detection logic identifies potential emergencies.
5. FastAPI receives and provides monitoring data.
6. The React Native mobile application displays the latest information.
7. Emergency notifications alert family members.

## 🚀 Future Enhancements

- Reliable background and closed-app remote push notifications.
- Secure live video streaming.
- Cloud-based monitoring and event history.
- Multiple family member accounts.
- Advanced activity analytics and fall detection.

## 🎯 Project Objective

To develop an intelligent, affordable, and IoT-enabled elderly monitoring solution that combines AI-based activity recognition, sensor monitoring, and mobile connectivity to improve safety and support independent living.

**Project Status:** Core prototype implemented. Further enhancements are planned.
