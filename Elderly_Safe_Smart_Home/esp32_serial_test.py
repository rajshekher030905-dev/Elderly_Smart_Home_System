import serial
import time

PORT = "COM4"
BAUD_RATE = 115200

try:
    esp32 = serial.Serial(
        PORT,
        BAUD_RATE,
        timeout=2
    )

    # ESP32 may reset when the serial port opens.
    time.sleep(2)

    esp32.reset_input_buffer()

    print("=" * 40)
    print(" ESP32 SERIAL MONITOR - PYTHON")
    print("=" * 40)
    print("Reading sensor data...")
    print("Press Ctrl+C to stop.\n")

    while True:
        line = esp32.readline().decode(
            "utf-8",
            errors="replace"
        ).strip()

        if line:
            print(line)

except serial.SerialException as error:
    print("Serial connection error:", error)
    print("Check COM4 and close Arduino Serial Monitor.")

except KeyboardInterrupt:
    print("\nTest stopped by user.")

finally:
    if "esp32" in locals() and esp32.is_open:
        esp32.close()

    print("Serial connection closed.")