import React, { useEffect, useState, useRef } from 'react';
import * as Notifications from 'expo-notifications';

Notifications.setNotificationHandler({
  handleNotification: async () => ({
    shouldShowBanner: true,
    shouldShowList: true,
    shouldPlaySound: true,
    shouldSetBadge: true,
  }),
});

const API_URL = 'http://10.172.1.166:8000';
import {
  View,
  Text,
  StyleSheet,
  ScrollView,
  StatusBar,
  TouchableOpacity,
} from 'react-native';

export default function App() {
  const [monitoring, setMonitoring] = useState({
    activity: 'WAITING',
    fall_detected: false,
    temperature: '--',
    humidity: '--',
    pir: 'WAITING',
    connection: 'DISCONNECTED',
  });

  const [apiConnected, setApiConnected] = useState(false);
  const previousFallRef = useRef(false);

useEffect(() => {
  async function setupNotifications() {
    const { status } = await Notifications.requestPermissionsAsync();

    if (status !== 'granted') {
      console.log('Notification permission not granted');
      return;
    }

  
    console.log('Emergency notifications enabled');
  }

  setupNotifications();
}, []);

  useEffect(() => {
    const fetchMonitoringData = async () => {
      try {
        const response = await fetch(`${API_URL}/status`);

        if (!response.ok) {
          throw new Error('Server error');
        }

        const data = await response.json();

        setMonitoring(data);
                if (data.fall_detected && !previousFallRef.current) {
          await Notifications.scheduleNotificationAsync({
            content: {
              title: '🚨 ELDERLY SAFE - EMERGENCY',
              body: 'Possible fall detected! Please check immediately.',
              sound: 'default',
              priority: Notifications.AndroidNotificationPriority.MAX,
              vibrate: [0, 500, 250, 500],
            
            },
            trigger: null,
          });
        }

        previousFallRef.current = data.fall_detected;
        setApiConnected(true);
      } catch (error) {
        setApiConnected(false);
      }
    };

    fetchMonitoringData();

    const interval = setInterval(fetchMonitoringData, 2000);

    return () => clearInterval(interval);
  }, []);

  return (
    <View style={styles.container}>
      <StatusBar barStyle="light-content" backgroundColor="#101827" />

      <ScrollView showsVerticalScrollIndicator={false}>

        <View style={styles.header}>
          <View>
            <Text style={styles.logo}>ELDERLY SAFE</Text>
            <Text style={styles.subtitle}>Smart Home Monitoring</Text>
          </View>
          <View style={styles.online}>
            <Text style={styles.onlineText}>● ONLINE</Text>
          </View>
        </View>

        <Text style={styles.welcome}>Family Dashboard</Text>
        <Text style={styles.description}>
          Monitoring your loved one's safety
        </Text>

        <View style={styles.statusCard}>
          <Text style={styles.cardLabel}>CURRENT ACTIVITY</Text>
          <Text style={styles.activity}>{monitoring.activity}</Text>
          <Text style={styles.smallText}>
            {apiConnected ? 'Live monitoring data' : 'Connecting to monitoring system...'}
          </Text>
        </View>

        <Text style={styles.sectionTitle}>Room Environment</Text>

        <View style={styles.row}>
          <View style={styles.sensorCard}>
            <Text style={styles.sensorIcon}>🌡️</Text>
            <Text style={styles.sensorValue}>{monitoring.temperature}°C</Text>
            <Text style={styles.sensorLabel}>Temperature</Text>
          </View>

          <View style={styles.sensorCard}>
            <Text style={styles.sensorIcon}>💧</Text>
            <Text style={styles.sensorValue}>{monitoring.humidity}%</Text>
            <Text style={styles.sensorLabel}>Humidity</Text>
          </View>
        </View>

        <Text style={styles.sectionTitle}>Live Room Camera</Text>

        <TouchableOpacity style={styles.cameraCard}>
          <Text style={styles.cameraIcon}>📹</Text>
          <Text style={styles.cameraTitle}>Room Camera</Text>
          <Text style={styles.smallText}>
            Camera streaming not connected yet
          </Text>
          <View style={styles.cameraButton}>
            <Text style={styles.buttonText}>OPEN CAMERA</Text>
          </View>
        </TouchableOpacity>

        <Text style={styles.sectionTitle}>Emergency Monitoring</Text>

        <View style={[
          styles.alertCard,
          monitoring.fall_detected && styles.emergencyAlertCard
        ]}>
          <Text style={[
            styles.alertTitle,
            monitoring.fall_detected && styles.emergencyAlertTitle
          ]}>
            {monitoring.fall_detected
              ? '🚨 POSSIBLE FALL DETECTED!'
              : 'No Active Emergency'}
          </Text>
          <Text style={styles.smallText}>
            {monitoring.fall_detected
              ? 'A possible fall has been detected. Please check immediately!'
              : 'Emergency alerts will appear here.'}
          </Text>
        </View>

        <View style={styles.footer}>
          <Text style={styles.footerText}>
            Elderly Safe Home · Family Companion
          </Text>
          <Text style={styles.footerText}>
            Prototype Version 1.0
          </Text>
        </View>

      </ScrollView>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#101827',
    paddingHorizontal: 20,
  },
  header: {
    marginTop: 55,
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  logo: {
    color: '#60A5FA',
    fontSize: 20,
    fontWeight: 'bold',
  },
  subtitle: {
    color: '#94A3B8',
    marginTop: 5,
  },
  online: {
    backgroundColor: '#123D32',
    padding: 10,
    borderRadius: 20,
  },
  onlineText: {
    color: '#4ADE80',
    fontWeight: 'bold',
    fontSize: 11,
  },
  welcome: {
    color: 'white',
    fontSize: 27,
    fontWeight: 'bold',
    marginTop: 35,
  },
  description: {
    color: '#94A3B8',
    marginTop: 7,
    marginBottom: 25,
  },
  statusCard: {
    backgroundColor: '#1E293B',
    padding: 22,
    borderRadius: 18,
  },
  cardLabel: {
    color: '#94A3B8',
    fontSize: 12,
    fontWeight: 'bold',
  },
  activity: {
    color: '#4ADE80',
    fontSize: 30,
    fontWeight: 'bold',
    marginTop: 12,
  },
  smallText: {
    color: '#94A3B8',
    fontSize: 12,
    marginTop: 8,
  },
  sectionTitle: {
    color: 'white',
    fontSize: 18,
    fontWeight: 'bold',
    marginTop: 28,
    marginBottom: 15,
  },
  row: {
    flexDirection: 'row',
    gap: 14,
  },
  sensorCard: {
    flex: 1,
    backgroundColor: '#1E293B',
    padding: 20,
    borderRadius: 16,
  },
  sensorIcon: {
    fontSize: 25,
  },
  sensorValue: {
    color: 'white',
    fontSize: 25,
    fontWeight: 'bold',
    marginTop: 12,
  },
  sensorLabel: {
    color: '#94A3B8',
    marginTop: 5,
    fontSize: 12,
  },
  cameraCard: {
    backgroundColor: '#1E293B',
    padding: 25,
    borderRadius: 18,
    alignItems: 'center',
  },
  cameraIcon: {
    fontSize: 40,
  },
  cameraTitle: {
    color: 'white',
    fontSize: 18,
    fontWeight: 'bold',
    marginTop: 12,
  },
  cameraButton: {
    backgroundColor: '#2563EB',
    padding: 13,
    borderRadius: 10,
    marginTop: 20,
    width: '100%',
    alignItems: 'center',
  },
  buttonText: {
    color: 'white',
    fontWeight: 'bold',
  },
  alertCard: {
    backgroundColor: '#123D32',
    padding: 20,
    borderRadius: 15,
  },
  alertTitle: {
    color: '#4ADE80',
    fontSize: 17,
    fontWeight: 'bold',
  },
  footer: {
    alignItems: 'center',
    marginTop: 35,
    marginBottom: 30,
  },
  footerText: {
    color: '#64748B',
    fontSize: 11,
    marginTop: 5,
  },
  emergencyAlertCard: {
  backgroundColor: '#7F1D1D',
  borderWidth: 2,
  borderColor: '#EF4444',
},

emergencyAlertTitle: {
  color: '#FFFFFF',
  fontSize: 19,
},
});